//! Full-screen Dataset Preview & Copy-on-Write Editor view backed by unified `DatasetStore`.
//!
//! Guarantees:
//! - Any column selectable for editing (NEVER hardcoded to a single column!)
//! - Edits stored in copy-on-write overlay (`Arc<DataTable>` never cloned!)
//! - Undo / Redo / Save As / Discard / Protected Close
//! - Direct "預測此列（含修改值）" and "批次預測（含修改值）" keeping exact StableRowId bindings!

use crate::state::WorkbenchApp;
use esur_core::WorkspacePage;
use esur_data::SortDirection;
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button, card, empty_state, loading_state},
    icons::Icon,
    theme::{c, radius, spx as px},
};
use gpui::{
    Context, FontWeight, IntoElement, ParentElement, Styled, div, prelude::*, uniform_list,
};

pub fn render_data(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();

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
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_size(px(24.0))
                                .font_weight(FontWeight::BOLD)
                                .child("資料預覽與編輯"),
                        )
                        .child(
                            div()
                                .text_size(px(12.5))
                                .text_color(c(t.muted))
                                .child("統一資料版本與 StableRowId 管理；修改儲存格後單筆與批次預測即時套用最新數值。"),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(6.0))
                        .child(
                            button(
                                "data-import-btn",
                                "匯入 CSV／Excel",
                                Some(Icon::Upload),
                                ButtonVariant::Primary,
                                app.table_loading,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.pick_and_import_data_file(cx);
                            })),
                        )
                        .child(
                            button(
                                "data-gen-10k",
                                "人工範例 10,000 列",
                                Some(Icon::Table),
                                ButtonVariant::Secondary,
                                app.table_loading,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.load_synthetic_table_rows(10_000, false, cx);
                            })),
                        )
                        .child(
                            button(
                                "data-save-as",
                                "另存 CSV",
                                Some(Icon::Download),
                                ButtonVariant::Secondary,
                                app.dataset.is_none(),
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                let _ = this.save_dataset_as_csv(cx);
                            })),
                        )
                        .child(
                            button(
                                "data-export-filtered",
                                "匯出篩選 CSV",
                                Some(Icon::Download),
                                ButtonVariant::Secondary,
                                app.dataset.is_none(),
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.export_current_table_csv(cx);
                            })),
                        )
                        .child(
                            button(
                                "data-close-ds",
                                "關閉資料集",
                                Some(Icon::X),
                                ButtonVariant::Danger,
                                app.dataset.is_none(),
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.request_close_dataset(cx);
                            })),
                        ),
                ),
        );

    if app.table_loading {
        page = page.child(loading_state("背景執行緒正在載入並索引資料表…", t));
    }

    let Some(ds) = app.dataset.clone() else {
        return page.child(empty_state(
            Icon::Table,
            "尚未載入資料集",
            "請點擊上方「匯入 CSV／Excel」或載入人工示範資料開始檢視、篩選、編輯與預測。",
            t,
        ));
    };

    let diag = ds.diagnostics();
    let matched = ds.filtered_indices().len();
    let total = ds.row_count();
    let edit_col = app.table_edit_col.min(ds.col_count().saturating_sub(1));
    let edit_col_name = ds
        .headers()
        .get(edit_col)
        .cloned()
        .unwrap_or_else(|| "欄位 1".into());
    let sel_rid = ds.selected_stable_row_id();

    // Status + Search + Filter + Edit toolbar
    let mut col_pills = div().flex().flex_wrap().gap(px(4.0));
    for (ci, h) in ds.headers().iter().take(12).enumerate() {
        let is_cur = ci == edit_col;
        col_pills = col_pills.child(
            div()
                .id(("edit-col-pill", ci))
                .cursor_pointer()
                .px(px(7.0))
                .py(px(2.0))
                .rounded(px(radius::SM))
                .bg(c(if is_cur { t.brand_pale } else { t.subtle }))
                .border_1()
                .border_color(c(if is_cur { t.brand } else { t.line }))
                .text_size(px(11.0))
                .text_color(c(if is_cur { t.brand } else { t.muted }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.select_dataset_edit_column(ci, cx);
                }))
                .child(h.clone()),
        );
    }

    page = page.child(
        card(t)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.0))
                    .child(badge(ds.source.label.clone(), BadgeTone::Brand, t))
                    .child(badge(
                        format!("符合 {matched}／{total} 列"),
                        BadgeTone::Teal,
                        t,
                    ))
                    .child(badge(format!("rev {}", ds.revision), BadgeTone::Neutral, t))
                    .when(ds.is_dirty(), |el| {
                        el.child(badge(
                            format!("未儲存修改 {} 格", ds.edited_cell_count()),
                            BadgeTone::Gold,
                            t,
                        ))
                    })
                    .child(badge(
                        format!("缺值 {} 格", diag.total_missing_cells),
                        BadgeTone::Neutral,
                        t,
                    ))
                    .when(
                        diag.nan_or_inf_cells > 0 || diag.malformed_cells > 0,
                        |el| {
                            el.child(badge(
                                format!(
                                    "異常 NaN/Inf={} · 格式錯={}",
                                    diag.nan_or_inf_cells, diag.malformed_cells
                                ),
                                BadgeTone::Warm,
                                t,
                            ))
                        },
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(220.0))
                            .child(app.table_search_input.clone()),
                    )
                    .child(
                        button(
                            "ds-undo",
                            "復原",
                            Some(Icon::Undo),
                            ButtonVariant::Secondary,
                            !ds.can_undo(),
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.undo_dataset_edit(cx))),
                    )
                    .child(
                        button(
                            "ds-redo",
                            "重做",
                            Some(Icon::Redo),
                            ButtonVariant::Secondary,
                            !ds.can_redo(),
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.redo_dataset_edit(cx))),
                    )
                    .when(ds.is_dirty(), |el| {
                        el.child(
                            button(
                                "ds-discard",
                                "放棄修改",
                                Some(Icon::RotateCcw),
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.discard_dataset_edits(cx);
                            })),
                        )
                    })
                    .when_some(sel_rid, |el, rid| {
                        el.child(
                            button(
                                "ds-predict-row",
                                format!("預測列 #{rid}"),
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
                        )
                    })
                    .child(
                        button(
                            "ds-batch-predict",
                            "以最新資料批次預測",
                            Some(Icon::FileSpreadsheet),
                            ButtonVariant::Secondary,
                            app.batch_busy,
                            t,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_batch_mode_with_current_dataset(cx);
                            this.run_batch_prediction(false, cx);
                        })),
                    ),
            )
            // Cell Editor Strip (edit ANY column of the selected StableRowId!)
            .child(
                div()
                    .pt(px(6.0))
                    .border_t_1()
                    .border_color(c(t.line_soft))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(c(t.muted))
                                    .child("編輯欄位："),
                            )
                            .child(col_pills),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(c(t.brand))
                                    .child(match sel_rid {
                                        Some(rid) => format!("列 #{rid} · {edit_col_name}"),
                                        None => "請點選下方資料列".into(),
                                    }),
                            )
                            .child(div().flex_1().child(app.table_edit_input.clone()))
                            .child(
                                button(
                                    "ds-apply-edit",
                                    "套用修改",
                                    Some(Icon::Check),
                                    ButtonVariant::Primary,
                                    sel_rid.is_none(),
                                    t,
                                )
                                .on_click(cx.listener(
                                    |this, _, _, cx| {
                                        let val = this.table_edit_input.read(cx).text().to_owned();
                                        this.apply_selected_cell_edit(val, cx);
                                    },
                                )),
                            ),
                    ),
            ),
    );

    // Virtualized Table Header (clickable sort headers!)
    let vis_cols = ds.col_count().min(8);
    let sort_col = ds.view.filter.sort_col;
    let sort_dir = ds.view.filter.sort_dir;
    let mut header_row = div()
        .h(px(34.0))
        .px(px(10.0))
        .bg(c(t.subtle))
        .border_b_1()
        .border_color(c(t.line))
        .flex()
        .items_center()
        .gap(px(8.0))
        .text_size(px(11.5))
        .font_weight(FontWeight::BOLD)
        .text_color(c(t.muted))
        .child(div().w(px(68.0)).child("StableID"));

    for c_idx in 0..vis_cols {
        let h_name = ds.headers()[c_idx].clone();
        let arrow = if sort_col == Some(c_idx) {
            match sort_dir {
                Some(SortDirection::Asc) => " ↑",
                Some(SortDirection::Desc) => " ↓",
                None => "",
            }
        } else {
            ""
        };
        header_row = header_row.child(
            div()
                .id(("tbl-sort", c_idx))
                .cursor_pointer()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .text_color(c(if sort_col == Some(c_idx) {
                    t.brand
                } else {
                    t.muted
                }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(ds_mut) = this.dataset.as_mut() {
                        ds_mut.toggle_sort(c_idx);
                    }
                    cx.notify();
                }))
                .child(format!("{h_name}{arrow}")),
        );
    }

    let ds_list = ds.clone();
    let list_el = uniform_list(
        "esur-data-main-ul",
        matched,
        cx.processor(move |_this, range: std::ops::Range<usize>, _, cx| {
            range
                .map(|vis_i| {
                    let backing_idx = ds_list.filtered_indices()[vis_i];
                    let rid = ds_list.stable_row_id_at(backing_idx).unwrap_or(0);
                    let is_sel = ds_list.selected_stable_row_id() == Some(rid);
                    let mut row = div()
                        .id(("data-row", vis_i))
                        .w_full()
                        .cursor_pointer()
                        .h(px(32.0))
                        .px(px(10.0))
                        .bg(c(if is_sel { t.brand_pale } else { t.surface }))
                        .hover(move |s| s.bg(c(if is_sel { t.brand_pale } else { t.hover })))
                        .border_b_1()
                        .border_color(c(t.line_soft))
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .text_size(px(12.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.select_dataset_row_and_sync_editor(rid, cx);
                        }))
                        .child(
                            div()
                                .w(px(68.0))
                                .flex_shrink_0()
                                .font_weight(if is_sel {
                                    FontWeight::BOLD
                                } else {
                                    FontWeight::NORMAL
                                })
                                .text_color(c(if is_sel { t.brand } else { t.muted }))
                                .child(format!("#{rid}")),
                        );

                    for c_idx in 0..vis_cols {
                        let edited = ds_list.is_cell_edited(rid, c_idx);
                        row = row.child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .font_weight(if edited {
                                    FontWeight::BOLD
                                } else {
                                    FontWeight::NORMAL
                                })
                                .text_color(c(if edited { t.gold } else { t.ink }))
                                .child(ds_list.cell_string(backing_idx, c_idx)),
                        );
                    }
                    row
                })
                .collect()
        }),
    )
    .track_scroll(&app.table_scroll)
    .size_full();

    page = page.child(
        div()
            .rounded(px(radius::MD))
            .border_1()
            .border_color(c(t.line))
            .bg(c(t.surface))
            .overflow_hidden()
            .child(header_row)
            .child(div().h(px(460.0)).w_full().child(list_el)),
    );

    page
}
