//! 1:1 Electron-faithful Model Composition & GPU Flow Editor (`desktop-electron/src/flow-editor.tsx`).
//!
//! Includes:
//! - Electron top bar (name input, `驗證流程`, primary `另存為模型`) + template & draft toolbar
//! - Node palette (`模型`, `加權融合`, `投票`, `分類門檻`, `條件分流`, `陰性救援`, etc.)
//! - High-performance GPU canvas with viewport culling, LOD, cached Bézier edges, box select, drag,
//!   pan, zoom, Undo/Redo, auto-layout, snap-to-grid, minimap, and private workspace draft save
//! - Right `250px` inspector panel + collapsible Developer GPU Benchmark telemetry drawer.

use crate::state::{PaneDragState, PaneDragTarget, WorkbenchApp};
use esur_flow::{FlowNodeType, FlowTemplate, SwitchOp, generate_stress_dag};
use esur_ui::{
    components::{BadgeTone, ButtonVariant, badge, button, card},
    icons::Icon,
    theme::{c, radius, spx as px},
};
use gpui::{Context, FontWeight, IntoElement, MouseButton, ParentElement, Styled, div, prelude::*};
use std::collections::HashSet;

pub fn render_flow(app: &WorkbenchApp, cx: &mut Context<WorkbenchApp>) -> impl IntoElement {
    let t = app.tokens();
    let (node_count, sel_count, zoom_pct, snap, minimap, is_dirty, primary_node, bench_snap) = {
        let fc = app.flow_canvas.read(cx);
        let pnode = fc
            .primary_selected
            .as_ref()
            .and_then(|id| fc.draft.nodes.iter().find(|n| &n.id == id))
            .cloned();
        (
            fc.draft.nodes.len(),
            fc.selected_ids.len(),
            (fc.zoom * 100.0).round() as i32,
            fc.draft.snap_to_grid,
            fc.show_minimap,
            fc.is_dirty(),
            pnode,
            fc.bench_snapshot(),
        )
    };

    // All 11 composition node types (primary 6 always shown + extended 5 when overflow expanded)
    let palette_kinds: &[FlowNodeType] = if app.flow_overflow_open {
        &[
            FlowNodeType::Input,
            FlowNodeType::Preprocessing,
            FlowNodeType::FeatureSelection,
            FlowNodeType::Model,
            FlowNodeType::Condition,
            FlowNodeType::Switch,
            FlowNodeType::Blend,
            FlowNodeType::Vote,
            FlowNodeType::Threshold,
            FlowNodeType::Rescue,
            FlowNodeType::Output,
        ]
    } else {
        &[
            FlowNodeType::Model,
            FlowNodeType::Blend,
            FlowNodeType::Vote,
            FlowNodeType::Threshold,
            FlowNodeType::Switch,
            FlowNodeType::Rescue,
        ]
    };

    let mut palette = div().flex().flex_wrap().items_center().gap(px(4.0));
    for (idx, &kind) in palette_kinds.iter().enumerate() {
        palette = palette.child(
            div()
                .id(("add-node", idx))
                .cursor_pointer()
                .h(px(24.0))
                .px(px(7.0))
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
                .child(format!("+ {}", kind.label_zh()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        let count = fc.draft.nodes.len() as f32;
                        let nid = fc.draft.add_node(
                            kind,
                            120.0 + (count % 5.0) * 60.0,
                            160.0 + (count % 4.0) * 44.0,
                        );
                        fc.selected_ids.clear();
                        fc.selected_ids.insert(nid.clone());
                        fc.primary_selected = Some(nid);
                        fc.mark_dirty_and_emit(cx);
                    });
                })),
        );
    }

    // Collapsible & resizable Inspector panel (default 250px matching Electron)
    let insp_w = app.flow_inspector_width.clamp(200.0, 420.0);
    let mut inspector = card(t)
        .id("flow-inspector-scroll")
        .w(px(insp_w))
        .h_full()
        .overflow_y_scroll()
        .flex_shrink_0()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(px(13.5))
                        .font_weight(FontWeight::BOLD)
                        .child("節點屬性與驗證"),
                )
                .child(
                    button(
                        "flow-hide-insp",
                        "收合",
                        None,
                        ButtonVariant::Ghost,
                        false,
                        t,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.flow_inspector_open = false;
                        cx.notify();
                    })),
                ),
        )
        .child(div().w_full().child(app.flow_search_input.clone()));

    if let Some(node) = &primary_node {
        let nid = node.id.clone();
        let nid_del = node.id.clone();
        let nid_dup = node.id.clone();
        let mut node_box = div()
            .p(px(10.0))
            .rounded(px(radius::SM))
            .bg(c(t.subtle))
            .border_1()
            .border_color(c(t.line))
            .flex()
            .flex_col()
            .gap(px(6.0))
            .text_size(px(12.0))
            .child(div().font_weight(FontWeight::BOLD).child(format!(
                "{} · {}",
                node.id,
                node.kind.label_zh()
            )))
            .child(div().text_color(c(t.muted)).child(format!(
                "座標：({}, {})",
                node.x.round() as i32,
                node.y.round() as i32
            )))
            .child(div().text_color(c(t.muted)).child(format!(
                "輸入來源：{}",
                if node.inputs.is_empty() {
                    "（起點）".into()
                } else {
                    node.inputs.join(", ")
                }
            )));

        if node.kind == FlowNodeType::Model {
            let mut m_list = div().flex().flex_wrap().gap(px(4.0));
            for (mi, m) in app.models.iter().take(6).enumerate() {
                let target_mid = m.id.clone();
                let target_nid = nid.clone();
                let is_sel = node.model_id.as_deref() == Some(m.id.as_str());
                m_list = m_list.child(
                    div()
                        .id(("fnode-m", mi))
                        .cursor_pointer()
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(radius::SM))
                        .bg(c(if is_sel { t.brand_pale } else { t.surface }))
                        .border_1()
                        .border_color(c(if is_sel { t.brand } else { t.line }))
                        .text_size(px(11.0))
                        .text_color(c(if is_sel { t.brand } else { t.ink }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.flow_canvas.update(cx, |fc, cx| {
                                if let Some(n) =
                                    fc.draft.nodes.iter_mut().find(|n| n.id == target_nid)
                                {
                                    n.model_id = Some(target_mid.clone());
                                    fc.mark_dirty_and_emit(cx);
                                }
                            });
                        }))
                        .child(m.name.clone()),
                );
            }
            node_box = node_box
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(c(t.muted))
                        .child("綁定模型："),
                )
                .child(m_list);
        }

        if let Some(w) = node.weight {
            let nid_wm = nid.clone();
            let nid_wp = nid.clone();
            node_box = node_box.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(format!("融合權重：{:.2} / {:.2}", w, 1.0 - w))
                    .child(
                        div()
                            .flex()
                            .gap(px(4.0))
                            .child(
                                button("fw-dn", "-0.05", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.flow_canvas.update(cx, |fc, cx| {
                                            if let Some(n) =
                                                fc.draft.nodes.iter_mut().find(|n| n.id == nid_wm)
                                            {
                                                n.weight = Some(
                                                    (n.weight.unwrap_or(0.5) - 0.05)
                                                        .clamp(0.05, 0.95),
                                                );
                                                fc.mark_dirty_and_emit(cx);
                                            }
                                        });
                                    })),
                            )
                            .child(
                                button("fw-up", "+0.05", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.flow_canvas.update(cx, |fc, cx| {
                                            if let Some(n) =
                                                fc.draft.nodes.iter_mut().find(|n| n.id == nid_wp)
                                            {
                                                n.weight = Some(
                                                    (n.weight.unwrap_or(0.5) + 0.05)
                                                        .clamp(0.05, 0.95),
                                                );
                                                fc.mark_dirty_and_emit(cx);
                                            }
                                        });
                                    })),
                            ),
                    ),
            );
        }

        if matches!(node.kind, FlowNodeType::Switch | FlowNodeType::Condition) {
            let nid_op = nid.clone();
            let cur_op = node.op.unwrap_or(SwitchOp::Lab);
            let mut op_row = div().flex().flex_wrap().gap(px(4.0));
            for (oi, op_choice) in [
                SwitchOp::Lab,
                SwitchOp::Present,
                SwitchOp::Eq,
                SwitchOp::Gte,
                SwitchOp::Lt,
            ]
            .into_iter()
            .enumerate()
            {
                let target_nid = nid_op.clone();
                op_row = op_row.child(
                    button(
                        ("fop", oi),
                        op_choice.as_str(),
                        None,
                        if cur_op == op_choice {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.flow_canvas.update(cx, |fc, cx| {
                            if let Some(n) = fc.draft.nodes.iter_mut().find(|n| n.id == target_nid)
                            {
                                n.op = Some(op_choice);
                                fc.mark_dirty_and_emit(cx);
                            }
                        });
                    })),
                );
            }
            node_box = node_box
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(c(t.muted))
                        .child("分流條件運算："),
                )
                .child(op_row);
        }

        if let Some(th) = node.threshold {
            let nid_m = nid.clone();
            let nid_p = nid.clone();
            node_box = node_box.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(format!("門檻：{th:.3}"))
                    .child(
                        div()
                            .flex()
                            .gap(px(4.0))
                            .child(
                                button("fth-dn", "-0.02", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.flow_canvas.update(cx, |fc, cx| {
                                            if let Some(n) =
                                                fc.draft.nodes.iter_mut().find(|n| n.id == nid_m)
                                            {
                                                n.threshold = Some(
                                                    (n.threshold.unwrap_or(0.5) - 0.02)
                                                        .clamp(0.01, 0.99),
                                                );
                                                fc.mark_dirty_and_emit(cx);
                                            }
                                        });
                                    })),
                            )
                            .child(
                                button("fth-up", "+0.02", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.flow_canvas.update(cx, |fc, cx| {
                                            if let Some(n) =
                                                fc.draft.nodes.iter_mut().find(|n| n.id == nid_p)
                                            {
                                                n.threshold = Some(
                                                    (n.threshold.unwrap_or(0.5) + 0.02)
                                                        .clamp(0.01, 0.99),
                                                );
                                                fc.mark_dirty_and_emit(cx);
                                            }
                                        });
                                    })),
                            ),
                    ),
            );
        }

        node_box = node_box.child(
            div()
                .flex()
                .gap(px(6.0))
                .child(
                    button(
                        "fnode-dup",
                        "複製節點",
                        Some(Icon::Copy),
                        ButtonVariant::Secondary,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.flow_canvas.update(cx, |fc, cx| {
                            let set = HashSet::from([nid_dup.clone()]);
                            fc.draft.copy_selected(&set);
                            fc.draft.paste();
                            fc.mark_dirty_and_emit(cx);
                        });
                    })),
                )
                .child(
                    button(
                        "fnode-del",
                        "刪除",
                        Some(Icon::Trash),
                        ButtonVariant::Danger,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.flow_canvas.update(cx, |fc, cx| {
                            let set = HashSet::from([nid_del.clone()]);
                            fc.draft.delete_nodes(&set);
                            fc.selected_ids.remove(&nid_del);
                            fc.primary_selected = fc.draft.nodes.first().map(|n| n.id.clone());
                            fc.mark_dirty_and_emit(cx);
                        });
                    })),
                ),
        );
        inspector = inspector.child(node_box);
    }

    if let Some(val) = &app.flow_validation {
        inspector = inspector.child(
            div()
                .p(px(8.0))
                .rounded(px(radius::SM))
                .bg(c(if val.valid {
                    t.brand_pale
                } else {
                    t.warn_surface
                }))
                .border_1()
                .border_color(c(if val.valid { t.line } else { t.warn_border }))
                .flex()
                .flex_col()
                .gap(px(3.0))
                .text_size(px(11.5))
                .text_color(c(if val.valid { t.brand } else { t.warm }))
                .child(if val.valid {
                    format!(
                        "DAG 檢查通過（{} 節點 · {} 模型）",
                        val.node_count, val.model_count
                    )
                } else {
                    format!("發現 {} 項拓樸錯誤", val.errors.len())
                })
                .children(
                    val.errors
                        .iter()
                        .take(4)
                        .map(|e| div().text_size(px(11.0)).child(format!("• {}", e.message))),
                ),
        );
    }

    if let Some(msg) = &app.flow_backend_msg {
        inspector = inspector.child(
            div()
                .text_size(px(11.5))
                .text_color(c(t.muted))
                .child(msg.clone()),
        );
    }

    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        // Electron Row 1: Title + Name Input + Validate + Save As Model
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
                                .text_size(px(25.0))
                                .font_weight(FontWeight::BOLD)
                                .child("流程編輯器"),
                        )
                        .when(is_dirty, |el| el.child(badge("未儲存草稿", BadgeTone::Gold, t))),
                )
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(6.0))
                        .child(div().w(px(180.0)).child(app.flow_name_input.clone()))
                        .child(
                            button("flow-open-doc", "開啟流程", Some(Icon::FolderOpen), ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_and_open_flow_document(cx);
                                })),
                        )
                        .child(
                            button("flow-save-draft", "儲存流程", Some(Icon::Check), ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let _ = this.save_flow_document(false, cx);
                                })),
                        )
                        .child(
                            button("flow-save-as", "另存新檔", Some(Icon::Download), ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let _ = this.save_flow_document(true, cx);
                                })),
                        )
                        .child(
                            button("flow-validate", "驗證流程", Some(Icon::Check), ButtonVariant::Secondary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.validate_or_save_flow(false, cx);
                                })),
                        )
                        .child(
                            button("flow-save-model", "另存為模型", Some(Icon::Upload), ButtonVariant::Primary, false, t)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.validate_or_save_flow(true, cx);
                                })),
                        ),
                ),
        )
        // P0-1 Crash Recovery Banner (when an unrecovered autosave snapshot exists!)
        .when_some(app.pending_flow_recovery.as_ref(), |el, rec| {
            el.child(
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
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(12.0))
                            .text_color(c(t.warm))
                            .child(format!(
                                "偵測到上次異常結束前的自動復原草稿：「{}」（{} 個節點）",
                                rec.name,
                                rec.graph.nodes.len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                button("flow-restore-rec", "恢復草稿", Some(Icon::RotateCcw), ButtonVariant::Primary, false, t)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.restore_pending_flow_recovery(cx);
                                    })),
                            )
                            .child(
                                button("flow-dismiss-rec", "忽略", None, ButtonVariant::Secondary, false, t)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.dismiss_pending_flow_recovery(cx);
                                    })),
                            ),
                    ),
            )
        })
        // P0-1 Recent Saved Flow Documents quick strip (proves saved docs survive Reset!)
        .when(!app.recent_flows.is_empty(), |el| {
            let mut rec_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(c(t.muted))
                        .child("最近儲存流程："),
                );
            for (ri, item) in app.recent_flows.iter().take(5).enumerate() {
                let p = item.path.clone();
                rec_row = rec_row.child(
                    button(
                        ("recent-flow", ri),
                        format!("{} ({} 節點)", item.name, item.node_count),
                        Some(Icon::FolderOpen),
                        ButtonVariant::Ghost,
                        false,
                        t,
                    )
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.request_open_flow_document(p.clone(), cx);
                    })),
                );
            }
            el.child(rec_row)
        })
        // Compact Row 2: Templates + Undo/Redo + Layout + Canvas Tools (24px sleek chips for generous 1040x700 canvas!)
        .child({
            let fchip = |id: &'static str, label: String, active: bool| {
                div()
                    .id(id)
                    .cursor_pointer()
                    .h(px(24.0))
                    .px(px(7.0))
                    .rounded(px(radius::SM))
                    .bg(c(if active { t.brand_pale } else { t.subtle }))
                    .border_1()
                    .border_color(c(if active { t.brand } else { t.line }))
                    .hover(|s| s.bg(c(t.hover)))
                    .flex()
                    .items_center()
                    .text_size(px(11.0))
                    .text_color(c(if active { t.brand } else { t.ink }))
                    .whitespace_nowrap()
                    .child(label)
            };
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.0))
                .child(fchip("tpl-blend", "雙模型融合".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.request_flow_template(FlowTemplate::DualBlend, cx);
                })))
                .child(fchip("tpl-vote", "多模型投票".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.request_flow_template(FlowTemplate::DualVote, cx);
                })))
                .child(fchip("tpl-switch", "條件分流".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.request_flow_template(FlowTemplate::ConditionalSwitch, cx);
                })))
                .child(fchip("tpl-rescue", "陰性救援".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.request_flow_template(FlowTemplate::NegativeRescue, cx);
                })))
                .child(fchip("flow-undo", "復原".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        if fc.draft.undo() {
                            fc.mark_dirty_and_emit(cx);
                        }
                    });
                })))
                .child(fchip("flow-redo", "重做".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        if fc.draft.redo() {
                            fc.mark_dirty_and_emit(cx);
                        }
                    });
                })))
                .child(fchip("flow-layout", "自動排列".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        fc.draft.auto_layout();
                        fc.fit_to_view(cx);
                        fc.mark_dirty_and_emit(cx);
                    });
                })))
                .child(fchip("flow-snap", if snap { "吸附:開" } else { "吸附:關" }.into(), snap).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        fc.draft.snap_to_grid = !fc.draft.snap_to_grid;
                        cx.notify();
                    });
                })))
                .child(fchip("flow-minimap", if minimap { "小地圖" } else { "無小地圖" }.into(), minimap).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| {
                        fc.show_minimap = !fc.show_minimap;
                        cx.notify();
                    });
                })))
                .child(fchip("flow-fit", format!("適合 {zoom_pct}%"), false).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| fc.fit_to_view(cx));
                })))
                .child(fchip("flow-reset-view", "重設視角".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas.update(cx, |fc, cx| fc.reset_view(cx));
                })))
                .when(sel_count >= 2, |el| {
                    el.child(fchip("flow-align-x", "對齊左".into(), false).on_click(cx.listener(|this, _, _, cx| {
                        this.flow_canvas.update(cx, |fc, cx| {
                            let min_x = fc.draft.nodes.iter().filter(|n| fc.selected_ids.contains(&n.id)).map(|n| n.x).fold(f32::INFINITY, f32::min);
                            if min_x.is_finite() {
                                for n in &mut fc.draft.nodes {
                                    if fc.selected_ids.contains(&n.id) { n.x = min_x; }
                                }
                                fc.mark_dirty_and_emit(cx);
                            }
                        });
                    })))
                    .child(fchip("flow-align-y", "對齊頂".into(), false).on_click(cx.listener(|this, _, _, cx| {
                        this.flow_canvas.update(cx, |fc, cx| {
                            let min_y = fc.draft.nodes.iter().filter(|n| fc.selected_ids.contains(&n.id)).map(|n| n.y).fold(f32::INFINITY, f32::min);
                            if min_y.is_finite() {
                                for n in &mut fc.draft.nodes {
                                    if fc.selected_ids.contains(&n.id) { n.y = min_y; }
                                }
                                fc.mark_dirty_and_emit(cx);
                            }
                        });
                    })))
                })
                .child(fchip("flow-toggle-toolbox", if app.flow_toolbox_open { "收工具箱" } else { "工具箱" }.into(), app.flow_toolbox_open).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_toolbox_open = !this.flow_toolbox_open;
                    cx.notify();
                })))
                .child(fchip("flow-toggle-insp", if app.flow_inspector_open { "收屬性" } else { "屬性" }.into(), app.flow_inspector_open).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_inspector_open = !this.flow_inspector_open;
                    cx.notify();
                })))
                .child(fchip("flow-focus-mode", if app.flow_focus_mode { "離開專注" } else { "專注" }.into(), app.flow_focus_mode).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_focus_mode = !this.flow_focus_mode;
                    if this.flow_focus_mode { this.flow_inspector_open = false; }
                    cx.notify();
                })))
                .child(fchip("flow-max-canvas", if app.flow_canvas_maximized { "還原" } else { "最大化" }.into(), app.flow_canvas_maximized).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_canvas_maximized = !this.flow_canvas_maximized;
                    cx.notify();
                })))
                .child(fchip("flow-overflow-nodes", if app.flow_overflow_open { "精簡節點" } else { "更多節點▾" }.into(), app.flow_overflow_open).on_click(cx.listener(|this, _, _, cx| {
                    this.flow_overflow_open = !this.flow_overflow_open;
                    cx.notify();
                })))
                .child(fchip("flow-reset", "重設草稿".into(), false).on_click(cx.listener(|this, _, _, cx| {
                    this.request_reset_flow_draft(cx);
                })))
        })
        // Row 3: Collapsible Node Palette (Toolbox)
        .when(app.flow_toolbox_open, |el| {
            el.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(palette)
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(t.muted))
                            .child(format!("節點 {node_count} · 選取 {sel_count}")),
                    ),
            )
        })
        // Row 4: GPU Canvas + Optional Resizable Inspector
        .child({
            let canvas_h = if app.flow_canvas_maximized || app.flow_focus_mode {
                640.0
            } else {
                470.0
            };
            let mut body = div()
                .w_full()
                .h(px(canvas_h))
                .flex()
                .gap(px(8.0))
                .child(div().flex_1().h_full().min_w_0().child(app.flow_canvas.clone()));
            if app.flow_inspector_open {
                let insp_w_drag = insp_w;
                body = body.child(
                    div()
                        .relative()
                        .h_full()
                        .flex_shrink_0()
                        .child(inspector)
                        .child(
                            div()
                                .id("split-flow-inspector")
                                .absolute()
                                .left(px(-4.0))
                                .top_0()
                                .bottom_0()
                                .w(px(8.0))
                                .cursor_col_resize()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, e: &gpui::MouseDownEvent, _, cx| {
                                        if e.click_count >= 2 {
                                            this.flow_inspector_width = 250.0;
                                            cx.notify();
                                            return;
                                        }
                                        this.pane_drag = Some(PaneDragState {
                                            target: PaneDragTarget::FlowInspector,
                                            start_x: f32::from(e.position.x),
                                            orig_width: insp_w_drag,
                                        });
                                        cx.notify();
                                    }),
                                ),
                        ),
                );
            }
            body
        })
        // Collapsible Developer Stress & Benchmark Strip (kept out of primary workspace unless expanded!)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .id("flow-toggle-dev-bench")
                        .cursor_pointer()
                        .text_size(px(11.5))
                        .text_color(c(t.muted))
                        .hover(move |s| s.text_color(c(t.ink)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.flow_dev_bench_open = !this.flow_dev_bench_open;
                            cx.notify();
                        }))
                        .child(if app.flow_dev_bench_open {
                            "▾ 隱藏開發者規模效能基準工具"
                        } else {
                            "▸ 開發者規模效能基準工具（100／500／1000／2000 節點獨立測試）"
                        }),
                )
                .when(app.flow_dev_bench_open, |el| {
                    let mut stress_row = div().flex().flex_wrap().items_center().gap(px(6.0));
                    for &n in &[100usize, 500, 1000, 2000] {
                        stress_row = stress_row.child(
                            button(
                                ("stress-dag", n),
                                format!("產生 {n} 節點"),
                                None,
                                ButtonVariant::Secondary,
                                false,
                                t,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.flow_canvas.update(cx, |fc, cx| {
                                    fc.set_draft(generate_stress_dag(n), cx);
                                });
                            })),
                        );
                    }
                    el.child(
                        card(t)
                            .child(stress_row)
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(c(t.muted))
                                    .child(format!(
                                        "CPU 繪圖回呼 P50={:.2}ms / P95={:.2}ms (n={}) · 實測幀間隔 P50={:.1}ms / P95={:.1}ms · 可見節點 {}/{} · 可見邊 {}/{}",
                                        bench_snap.cpu_paint_callback_ms.p50,
                                        bench_snap.cpu_paint_callback_ms.p95,
                                        bench_snap.cpu_paint_callback_ms.sample_count,
                                        bench_snap.frame_interval_ms.p50,
                                        bench_snap.frame_interval_ms.p95,
                                        bench_snap.visible_nodes,
                                        bench_snap.total_nodes,
                                        bench_snap.visible_edges,
                                        bench_snap.total_edges,
                                    )),
                            ),
                    )
                }),
        )
}
