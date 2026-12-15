//! 1:1 Electron-faithful R4-A1-Optimized Inference Structure & Live Path Diagram
//! (mirrored directly from `desktop-electron/src/inference-diagram.tsx` and `inference-diagram.css`).
//!
//! Strict data-integrity guarantees:
//! - Driven exclusively by verified backend `model.inferenceStructure`, `model.thresholds`,
//!   `model.components`, and `prediction.stages`.
//! - NEVER hardcodes fallback thresholds, fusion weights, or rescue diagnosis blocks for formal models.
//! - Displays explicit "未知／未設定" when optional metadata is absent.
//! - Opening this diagram NEVER loads model weights or triggers inference.

use esur_core::{ModelSummary, PredictionResult, StageDecision};
use esur_ui::{
    icons::{Icon, icon_svg},
    theme::{ThemeTokens, c, radius, spx as px},
};
use gpui::{FontWeight, IntoElement, ParentElement, SharedString, Styled, div};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct R4StructureSpec {
    pub model_name: String,
    pub model_version: String,
    pub lab_count: Option<usize>,
    pub rescue_blocks: Vec<String>,
    pub cb_weight: Option<f64>,
    pub tp_weight: Option<f64>,
    pub thresholds: BTreeMap<String, f64>,
    pub causilo_name: String,
    pub catboost_name: String,
    pub tabpfn_name: String,
    pub context_required: bool,
    pub context_bound: bool,
    pub is_synthetic_demo: bool,
}

impl R4StructureSpec {
    /// Extracts R4 structure strictly from backend-provided `ModelSummary` metadata.
    /// NEVER injects hardcoded fallback thresholds, fusion weights, or rescue blocks!
    pub fn from_model(model: &ModelSummary) -> Option<Self> {
        let inf = model.inference_structure.as_ref()?;
        let kind = inf.get("kind").and_then(|v| v.as_str())?;
        if kind != "r4_a1_optimized" {
            return None;
        }
        let lab_count = inf
            .get("labCount")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
            .map(|n| n as usize);
        let rescue_blocks: Vec<String> = inf
            .get("rescueBlocks")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let weights = inf.get("weights").and_then(|v| v.as_object());
        let cb_weight = weights
            .and_then(|w| w.get("catboost_k4"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let tp_weight = weights
            .and_then(|w| w.get("tabpfn_fast_k2"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());

        let find_comp = |needle: &str, label: &str| -> String {
            model
                .components
                .iter()
                .find(|comp| comp.name.to_lowercase().contains(needle))
                .map(|comp| comp.name.clone())
                .unwrap_or_else(|| label.to_owned())
        };

        Some(Self {
            model_name: model.name.clone(),
            model_version: model.version.clone(),
            lab_count,
            rescue_blocks,
            cb_weight,
            tp_weight,
            thresholds: model.thresholds.clone(),
            causilo_name: find_comp("causilo", "Causilo 1.5.1 K2"),
            catboost_name: find_comp("catboost", "CatBoost K4"),
            tabpfn_name: find_comp("tabpfn", "TabPFN-3.5-Fast K2"),
            context_required: model.context_required,
            context_bound: model.context_bound,
            is_synthetic_demo: model.demo
                || model.name.contains("Synthetic")
                || model.source_label.contains("示範"),
        })
    }

    pub fn has_complete_formal_spec(&self) -> bool {
        self.lab_count.is_some()
            && !self.rescue_blocks.is_empty()
            && self.cb_weight.is_some()
            && self.tp_weight.is_some()
            && self.thresholds.contains_key("l2")
            && self.thresholds.contains_key("lab_minus_causilo")
    }
}

fn find_executed<'a>(
    pred: Option<&'a PredictionResult>,
    stage_id: &str,
) -> Option<&'a StageDecision> {
    pred?
        .stages
        .iter()
        .find(|s| s.stage_id == stage_id && s.status == "executed")
}

fn find_stage<'a>(pred: Option<&'a PredictionResult>, stage_id: &str) -> Option<&'a StageDecision> {
    pred?.stages.iter().find(|s| s.stage_id == stage_id)
}

fn fmt_num(v: f64) -> String {
    let s = format!("{v:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn flow_arrow(highlighted: bool, t: ThemeTokens) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .py(px(1.0))
        .text_size(px(12.0))
        .font_weight(FontWeight::BOLD)
        .text_color(c(if highlighted { t.teal } else { t.muted }))
        .child("↓")
}

fn flow_step_box(
    active: bool,
    title: impl Into<SharedString>,
    lines: Vec<(String, bool)>,
    t: ThemeTokens,
) -> gpui::Div {
    let mut box_el = div()
        .relative()
        .px(px(14.0))
        .py(px(6.0))
        .rounded(px(radius::MD))
        .border_1()
        .border_color(c(if active { t.teal } else { t.line }))
        .bg(c(if active { t.brand_pale } else { t.surface }))
        .flex()
        .flex_col()
        .items_center()
        .gap(px(1.0));

    if active {
        box_el = box_el.child(
            div()
                .absolute()
                .left(px(8.0))
                .top(px(7.0))
                .text_size(px(12.5))
                .font_weight(FontWeight::BOLD)
                .text_color(c(t.teal))
                .child("✓"),
        );
    }

    box_el = box_el.child(
        div()
            .text_size(px(13.5))
            .font_weight(FontWeight::BOLD)
            .text_color(c(t.ink))
            .child(title.into()),
    );

    for (line, emphasize_exit) in lines {
        box_el = box_el.child(
            div()
                .text_size(px(12.5))
                .font_weight(if emphasize_exit {
                    FontWeight::BOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(c(if emphasize_exit {
                    t.teal
                } else if active {
                    t.ink
                } else {
                    t.muted
                }))
                .child(line),
        );
    }

    box_el
}

fn value_lines(
    stage: Option<&StageDecision>,
    threshold: Option<f64>,
    weight: Option<f64>,
    extra: Option<String>,
) -> Vec<(String, bool)> {
    let mut out = Vec::new();
    let share = stage.and_then(|s| s.weight).or(weight);
    let limit = stage.and_then(|s| s.threshold).or(threshold);
    if let Some(w) = share {
        out.push((format!("融合權重 {:.0}%", w * 100.0), false));
    }
    if let Some(sc) = stage.and_then(|s| s.score) {
        out.push((format!("分數 {}", fmt_num(sc)), false));
    }
    if let Some(th) = limit {
        out.push((format!("陽性門檻 ≥ {}", fmt_num(th)), false));
    }
    if let Some(ex) = extra {
        out.push((ex, false));
    }
    out
}

/// Renders the Electron-faithful R4-A1-Optimized flowchart (static structure OR live path overlay).
/// Matches `desktop-electron/src/inference-diagram.tsx` layout (`1fr 2fr` branches, `1fr 3fr` decision split,
/// vertical stem lines, arrows, and `✓` active markers) with ZERO hardcoded fallback parameters.
pub fn render_r4_structure_diagram(
    spec: &R4StructureSpec,
    prediction: Option<&PredictionResult>,
    t: ThemeTokens,
) -> impl IntoElement {
    let routing = find_executed(prediction, "lab_routing");
    let minus = find_executed(prediction, "lab_minus_causilo");
    let cb = find_executed(prediction, "stage1_catboost_k4");
    let tp = find_executed(prediction, "stage1_tabpfn_k2");
    let blend = find_executed(prediction, "stage1_l2_blend");
    let rescue = find_executed(prediction, "stage2_rescue");
    let check = find_stage(prediction, "stage2_rescue");

    let is_lab_minus = routing.and_then(|s| s.route.as_deref()) == Some("LAB_MINUS");
    let is_lab_plus = routing.and_then(|s| s.route.as_deref()) == Some("LAB_PLUS");
    let blend_pos = blend.and_then(|s| s.prediction) == Some(1);
    let blend_neg = blend.and_then(|s| s.prediction) == Some(0);
    let not_applicable_exit = blend_neg && check.is_some_and(|c| c.status == "not_applicable");

    let t_lm = spec.thresholds.get("lab_minus_causilo").copied();
    let t_l2 = spec.thresholds.get("l2").copied();
    let t_res = spec.thresholds.get("rescue_causilo").copied();

    let lab_desc = match spec.lab_count {
        Some(n) => {
            format!("解析欄位與缺失值、對應主診斷區塊。{n} 項 LAB 中是否至少一項有有效值？（含 0）")
        }
        None => "解析欄位與缺失值、對應主診斷區塊。（套件未提供 LAB 欄位數）".to_owned(),
    };
    let blocks_label = if spec.rescue_blocks.is_empty() {
        "主診斷屬於（套件未提供救援診斷區塊）？".to_owned()
    } else {
        format!("主診斷屬於 {}？", spec.rescue_blocks.join("、"))
    };

    let mut root = div().flex().flex_col().gap(px(6.0));

    if spec.is_synthetic_demo {
        root = root.child(
            div()
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(radius::SM))
                .bg(c(t.brand_pale))
                .border_1()
                .border_color(c(t.line))
                .text_size(px(12.0))
                .text_color(c(t.brand))
                .child("人工展示套件：此結構圖係依套件中繼資料呈現，僅供流程與路由展示。"),
        );
    }

    if spec.context_required && !spec.context_bound {
        root = root.child(
            div()
                .px(px(12.0))
                .py(px(8.0))
                .rounded(px(radius::SM))
                .bg(c(t.warn_surface))
                .border_1()
                .border_color(c(t.warn_border))
                .flex()
                .items_center()
                .gap(px(8.0))
                .text_size(px(12.0))
                .text_color(c(t.warm))
                .child(icon_svg(Icon::AlertTriangle, 14.0, c(t.warm)))
                .child("尚未綁定推論上下文（仍可完整檢視推論結構，且未載入大型模型權重）。"),
        );
    }

    // Top step: 資料前處理 → LAB 分流
    root = root.child(flow_step_box(
        routing.is_some(),
        "資料前處理 → LAB 分流",
        vec![(lab_desc, false)],
        t,
    ));

    // Branches: 1fr (LAB−) vs 2fr (LAB+)
    let lab_minus_lane = div()
        .w(px(270.0))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .items_stretch()
        .child(
            div()
                .py(px(6.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(if is_lab_minus { t.teal } else { t.muted }))
                .child("↓ 否 · LAB−"),
        )
        .child(flow_step_box(
            minus.is_some(),
            spec.causilo_name.clone(),
            value_lines(minus, t_lm, None, Some("直接分類，不進入救援".into())),
            t,
        ))
        .child(
            div()
                .flex_1()
                .min_h(px(24.0))
                .flex()
                .justify_center()
                .child(
                    div()
                        .w(px(2.0))
                        .h_full()
                        .bg(c(if is_lab_minus { t.teal } else { t.line })),
                ),
        )
        .child(flow_arrow(is_lab_minus, t));

    let retain_lane = div()
        .w(px(130.0))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .items_stretch()
        .child(
            div()
                .py(px(6.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(if blend_pos { t.teal } else { t.muted }))
                .child("↓ 陽性"),
        )
        .child(flow_step_box(blend_pos, "保留陽性", Vec::new(), t))
        .child(
            div()
                .flex_1()
                .min_h(px(24.0))
                .flex()
                .justify_center()
                .child(
                    div()
                        .w(px(2.0))
                        .h_full()
                        .bg(c(if blend_pos { t.teal } else { t.line })),
                ),
        )
        .child(flow_arrow(blend_pos, t));

    let rescue_lines = match t_res {
        None => vec![("套件未設定救援門檻，略過救援".to_owned(), false)],
        Some(th) => value_lines(
            rescue,
            Some(th),
            None,
            Some("達門檻才改判陽性（0 → 1），否則維持陰性".into()),
        ),
    };

    let rescue_lane = div()
        .flex_1()
        .flex()
        .flex_col()
        .items_stretch()
        .child(
            div()
                .py(px(6.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(if blend_neg { t.teal } else { t.muted }))
                .child("↓ 陰性"),
        )
        .child(flow_step_box(
            blend_neg,
            blocks_label,
            vec![("否 → 維持陰性，直接輸出".to_owned(), not_applicable_exit)],
            t,
        ))
        .child(
            div()
                .py(px(5.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(if rescue.is_some() { t.teal } else { t.muted }))
                .child("↓ 是"),
        )
        .child(flow_step_box(
            rescue.is_some(),
            format!("第二階段 · {} 救援", spec.causilo_name),
            rescue_lines,
            t,
        ))
        .child(flow_arrow(rescue.is_some() || not_applicable_exit, t));

    let lab_plus_lane = div()
        .flex_1()
        .flex()
        .flex_col()
        .items_stretch()
        .child(
            div()
                .py(px(6.0))
                .flex()
                .items_center()
                .justify_center()
                .text_size(px(13.0))
                .font_weight(FontWeight::BOLD)
                .text_color(c(if is_lab_plus { t.teal } else { t.muted }))
                .child("↓ 是 · LAB+"),
        )
        .child(
            div()
                .flex()
                .gap(px(8.0))
                .child(div().flex_1().child(flow_step_box(
                    cb.is_some(),
                    spec.catboost_name.clone(),
                    value_lines(
                        cb,
                        None,
                        spec.cb_weight,
                        if spec.cb_weight.is_none() {
                            Some("融合權重：未提供".into())
                        } else {
                            None
                        },
                    ),
                    t,
                )))
                .child(div().flex_1().child(flow_step_box(
                    tp.is_some(),
                    spec.tabpfn_name.clone(),
                    value_lines(
                        tp,
                        None,
                        spec.tp_weight,
                        if spec.tp_weight.is_none() {
                            Some("融合權重：未提供".into())
                        } else {
                            None
                        },
                    ),
                    t,
                ))),
        )
        .child(flow_arrow(blend.is_some(), t))
        .child(flow_step_box(
            blend.is_some(),
            "第一階段 · L2 加權融合",
            value_lines(
                blend,
                t_l2,
                None,
                Some(if t_l2.is_none() {
                    "陽性門檻：未提供 · 陽性直接保留，陰性檢查救援資格".into()
                } else {
                    "陽性直接保留，陰性檢查救援資格".into()
                }),
            ),
            t,
        ))
        .child(
            div()
                .flex()
                .gap(px(8.0))
                .child(retain_lane)
                .child(rescue_lane),
        );

    root = root.child(
        div()
            .flex()
            .gap(px(14.0))
            .items_stretch()
            .child(lab_minus_lane)
            .child(lab_plus_lane),
    );

    // Final classification node
    let final_title = match prediction {
        Some(res) => format!(
            "最終分類 · {}",
            if !res.label.is_empty() {
                res.label.as_str()
            } else if res.positive {
                "陽性"
            } else {
                "陰性"
            }
        ),
        None => "最終分類 · 陰性（0）／陽性（1）".to_owned(),
    };
    let mut final_lines = Vec::new();
    if let Some(res) = prediction {
        let route_txt = res
            .route_label
            .as_deref()
            .or(res.route.as_deref())
            .unwrap_or("未提供分支");
        let score_txt = res.score.map(fmt_num).unwrap_or_else(|| "不適用".into());
        let thr_txt = res
            .threshold
            .map(fmt_num)
            .unwrap_or_else(|| "不適用".into());
        final_lines.push((
            format!("{route_txt} · 分數 {score_txt} · 實際採用門檻 {thr_txt}"),
            false,
        ));
    }
    root = root.child(flow_step_box(
        prediction.is_some(),
        final_title,
        final_lines,
        t,
    ));

    if let Some(c_stage) = check {
        let reason = c_stage
            .reason
            .as_deref()
            .or(c_stage.note.as_deref())
            .unwrap_or("");
        root = root.child(
            div()
                .mt(px(4.0))
                .flex()
                .justify_center()
                .text_size(px(12.5))
                .text_color(c(t.muted))
                .child(format!("第二階段{} · {reason}", c_stage.status_label)),
        );
    }

    root
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn r4_spec_never_hardcodes_missing_weights_or_rescue_blocks() {
        let model = ModelSummary {
            id: "r4-incomplete".into(),
            name: "Incomplete R4".into(),
            inference_structure: Some(json!({
                "kind": "r4_a1_optimized"
            })),
            ..Default::default()
        };
        let spec = R4StructureSpec::from_model(&model).expect("parses r4 kind");
        assert_eq!(spec.lab_count, None);
        assert!(spec.rescue_blocks.is_empty());
        assert_eq!(spec.cb_weight, None);
        assert_eq!(spec.tp_weight, None);
        assert!(!spec.has_complete_formal_spec());
    }
}
