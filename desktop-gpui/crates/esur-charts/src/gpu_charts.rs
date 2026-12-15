//! Native GPUI D3D11 GPU-rendered charts:
//! - Interactive Threshold Metric Curve (F1 / Precision / Recall)
//! - ROC & Precision-Recall Curves
//! - Paired SHAP Feature Contribution Bar Chart

use crate::optimizer::{CurvePoint, ThresholdCurve101};
use esur_core::ShapGroup;
use esur_ui::theme::{FONT_UI, ThemeTokens, c, radius, spx};
use gpui::{
    BorderStyle, Bounds, FontWeight, IntoElement, ParentElement, PathBuilder, Styled, TextAlign,
    TextRun, canvas, div, font, point, px, quad, size,
};

/// Renders the interactive 101-point F1 / Precision / Recall curve via GPUI `PathBuilder`.
pub fn render_threshold_curve_canvas(
    curve: ThresholdCurve101,
    threshold: f64,
    t: ThemeTokens,
) -> impl IntoElement {
    let f1_pts = curve.f1;
    let pr_pts = curve.precision;
    let rc_pts = curve.recall;
    let th = threshold.clamp(0.0, 1.0) as f32;

    canvas(
        move |_bounds, _window, _cx| (),
        move |bounds, _, window, cx| {
            let ox = f32::from(bounds.origin.x);
            let oy = f32::from(bounds.origin.y);
            let w = f32::from(bounds.size.width).max(100.0);
            let h = f32::from(bounds.size.height).max(80.0);
            let pad_l = 36.0f32;
            let pad_r = 14.0f32;
            let pad_t = 12.0f32;
            let pad_b = 24.0f32;
            let pw = (w - pad_l - pad_r).max(40.0);
            let ph = (h - pad_t - pad_b).max(40.0);

            // Background + gridlines
            window.paint_quad(quad(
                bounds,
                px(radius::SM),
                c(t.subtle),
                px(1.0),
                c(t.line),
                BorderStyle::Solid,
            ));

            for step in 0..=4 {
                let frac = step as f32 * 0.25;
                let gy = oy + pad_t + ph * (1.0 - frac);
                window.paint_quad(quad(
                    Bounds::new(point(px(ox + pad_l), px(gy)), size(px(pw), px(1.0))),
                    px(0.0),
                    c(t.line_soft),
                    px(0.0),
                    c(t.line_soft),
                    BorderStyle::Solid,
                ));
                let lbl = format!("{frac:.2}");
                let run = TextRun {
                    len: lbl.len(),
                    font: font(FONT_UI),
                    color: c(t.muted).into(),
                    background_color: None,
                    underline: None,
                    strikethrough: None,
                };
                let shaped = window
                    .text_system()
                    .shape_line(lbl.into(), spx(10.0), &[run], None);
                let _ = shaped.paint(
                    point(px(ox + 4.0), px(gy - 6.0)),
                    spx(12.0),
                    TextAlign::Left,
                    None,
                    window,
                    cx,
                );
            }

            let paint_line =
                |vals: &[f64], color: u32, stroke_w: f32, window: &mut gpui::Window| {
                    if vals.len() < 2 {
                        return;
                    }
                    let mut pb = PathBuilder::stroke(px(stroke_w));
                    for (i, &v) in vals.iter().enumerate() {
                        let x = ox + pad_l + (i as f32 / (vals.len() - 1) as f32) * pw;
                        let y = oy + pad_t + (1.0 - (v.clamp(0.0, 1.0) as f32)) * ph;
                        if i == 0 {
                            pb.move_to(point(px(x), px(y)));
                        } else {
                            pb.line_to(point(px(x), px(y)));
                        }
                    }
                    if let Ok(path) = pb.build() {
                        window.paint_path(path, c(color));
                    }
                };

            paint_line(&pr_pts, t.gold, 2.0, window);
            paint_line(&rc_pts, t.purple, 2.0, window);
            paint_line(&f1_pts, t.teal, 3.0, window);

            // Vertical current-threshold marker
            let mx = ox + pad_l + th * pw;
            window.paint_quad(quad(
                Bounds::new(point(px(mx - 1.0), px(oy + pad_t)), size(px(2.0), px(ph))),
                px(0.0),
                c(t.ink),
                px(0.0),
                c(t.ink),
                BorderStyle::Solid,
            ));
        },
    )
    .w_full()
    .h(spx(196.0))
}

/// Renders a GPU ROC or Precision-Recall curve card with area score badge.
pub fn render_roc_pr_card(
    title: &'static str,
    metric_label: String,
    points: Vec<CurvePoint>,
    diagonal: bool,
    stroke_color: u32,
    t: ThemeTokens,
) -> impl IntoElement {
    div()
        .flex_1()
        .min_w(spx(220.0))
        .p(spx(10.0))
        .rounded(spx(radius::MD))
        .bg(c(t.surface))
        .border_1()
        .border_color(c(t.line))
        .flex()
        .flex_col()
        .gap(spx(6.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_size(spx(12.5))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(t.ink))
                        .child(title),
                )
                .child(
                    div()
                        .text_size(spx(12.0))
                        .font_weight(FontWeight::BOLD)
                        .text_color(c(stroke_color))
                        .child(metric_label),
                ),
        )
        .child(
            canvas(
                move |_bounds, _window, _cx| (),
                move |bounds, _, window, _| {
                    let ox = f32::from(bounds.origin.x);
                    let oy = f32::from(bounds.origin.y);
                    let w = f32::from(bounds.size.width).max(60.0);
                    let h = f32::from(bounds.size.height).max(60.0);
                    let pad = 10.0f32;
                    let pw = (w - pad * 2.0).max(20.0);
                    let ph = (h - pad * 2.0).max(20.0);

                    window.paint_quad(quad(
                        bounds,
                        px(radius::XS),
                        c(t.subtle),
                        px(1.0),
                        c(t.line_soft),
                        BorderStyle::Solid,
                    ));

                    if diagonal {
                        let mut diag = PathBuilder::stroke(px(1.0));
                        diag.move_to(point(px(ox + pad), px(oy + pad + ph)));
                        diag.line_to(point(px(ox + pad + pw), px(oy + pad)));
                        if let Ok(p) = diag.build() {
                            window.paint_path(p, c(t.line));
                        }
                    }

                    if points.len() >= 2 {
                        let mut pb = PathBuilder::stroke(px(2.4));
                        for (i, pt) in points.iter().enumerate() {
                            let x = ox + pad + (pt.x.clamp(0.0, 1.0) as f32) * pw;
                            let y = oy + pad + (1.0 - pt.y.clamp(0.0, 1.0) as f32) * ph;
                            if i == 0 {
                                pb.move_to(point(px(x), px(y)));
                            } else {
                                pb.line_to(point(px(x), px(y)));
                            }
                        }
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, c(stroke_color));
                        }
                    }
                },
            )
            .w_full()
            .h(spx(130.0)),
        )
}

/// Renders Electron-aligned paired SHAP log-odds contribution bars (拉低 left / 推高 right).
pub fn render_shap_bars(groups: &[ShapGroup], t: ThemeTokens) -> impl IntoElement {
    let max_abs = groups.iter().map(|g| g.value.abs()).fold(0.05f64, f64::max);

    let mut list = div().flex().flex_col().gap(spx(6.0));
    for g in groups.iter().take(12) {
        let ratio = ((g.value.abs() / max_abs) as f32).clamp(0.02, 1.0);
        let is_pos = g.value >= 0.0;
        list = list.child(
            div()
                .flex()
                .items_center()
                .gap(spx(8.0))
                .text_size(spx(12.0))
                .child(
                    div()
                        .w(spx(136.0))
                        .flex_shrink_0()
                        .text_color(c(t.ink))
                        .child(g.name.clone()),
                )
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .items_center()
                        .gap(spx(3.0))
                        .child(
                            div()
                                .flex_1()
                                .h(spx(12.0))
                                .rounded(spx(3.0))
                                .bg(c(t.subtle))
                                .flex()
                                .justify_end()
                                .child(if !is_pos {
                                    div()
                                        .h_full()
                                        .w(gpui::relative(ratio))
                                        .rounded(spx(3.0))
                                        .bg(c(t.down_bar))
                                } else {
                                    div()
                                }),
                        )
                        .child(div().w(spx(1.0)).h(spx(16.0)).bg(c(t.line)))
                        .child(
                            div()
                                .flex_1()
                                .h(spx(12.0))
                                .rounded(spx(3.0))
                                .bg(c(t.subtle))
                                .child(if is_pos {
                                    div()
                                        .h_full()
                                        .w(gpui::relative(ratio))
                                        .rounded(spx(3.0))
                                        .bg(c(t.up_bar))
                                } else {
                                    div()
                                }),
                        ),
                )
                .child(
                    div()
                        .w(spx(68.0))
                        .text_right()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(c(if is_pos { t.warm } else { t.teal }))
                        .child(format!("{:+.4}", g.value)),
                ),
        );
    }
    list
}
