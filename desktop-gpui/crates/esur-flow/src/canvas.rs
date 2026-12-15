//! High-performance GPU-accelerated Flow Editor Canvas (`gpui::canvas` + cached edge paths
//! + viewport culling + LOD + box selection + multi-select + port wiring + minimap).
//!
//! Designed for 60 FPS (P95 frame time < 16.7ms) across 100, 500, 1,000, and 2,000 nodes:
//! - Stores graph inside `Arc<FlowDraft>` / dirty generation counter so `render()` NEVER clones
//!   all nodes/edges on static frames.
//! - Applies strict viewport AABB culling and LOD (omits port dots & card text below zoom thresholds).
//! - Caches world-space cubic Bézier control points and only recomputes when topology or dragged
//!   node positions change (`dirty_rev`).

use crate::{
    document::{FlowDocument, FlowViewportState},
    graph::{FlowDraft, FlowNodeType, GRID_STEP, NODE_HEIGHT, NODE_WIDTH},
};
use esur_ui::theme::{FONT_UI, ThemeTokens, c};
use gpui::{
    BorderStyle, Bounds, ContentMask, Context, EventEmitter, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, PathBuilder, Pixels, Render, ScrollDelta, ScrollEvent,
    SharedString, TextAlign, TextRun, Window, canvas, div, font, hsla, point, prelude::*, px, quad,
    size,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet},
    rc::Rc,
    time::Instant,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PercentilesMs {
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
    pub sample_count: usize,
}

impl PercentilesMs {
    pub fn from_samples(samples: &[f32]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut s = samples.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        let n = s.len();
        Self {
            p50: s[n / 2],
            p95: s[((n as f32 * 0.95) as usize).min(n - 1)],
            p99: s[((n as f32 * 0.99) as usize).min(n - 1)],
            max: s[n - 1],
            sample_count: n,
        }
    }
}

/// Independent per-scale GPU/Canvas benchmark telemetry snapshot.
/// Explicitly separates CPU paint callback time, wall-clock frame-to-frame interval,
/// and input-to-paint latency — NEVER misrepresenting CPU callback timing as D3D11 GPU present FPS.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CanvasBenchSnapshot {
    pub total_nodes: usize,
    pub total_edges: usize,
    pub visible_nodes: usize,
    pub visible_edges: usize,
    pub viewport_width_px: f32,
    pub viewport_height_px: f32,
    pub zoom: f32,
    pub warmup_discarded: usize,
    pub cpu_paint_callback_ms: PercentilesMs,
    pub frame_interval_ms: PercentilesMs,
    pub input_to_paint_ms: PercentilesMs,
    pub effective_cadence_fps: f32,
    pub long_frames_over_16_7ms: usize,
    pub dropped_frames_over_33_3ms: usize,
    pub timing_note: String,
}

#[derive(Clone, Debug)]
pub enum FlowCanvasEvent {
    SelectionChanged(Option<String>),
    GraphModified,
}

#[derive(Clone, Copy)]
enum DragMode {
    Pan {
        start_sx: f32,
        start_sy: f32,
        orig_pan_x: f32,
        orig_pan_y: f32,
    },
    Nodes {
        start_wx: f32,
        start_wy: f32,
    },
    BoxSelect {
        start_sx: f32,
        start_sy: f32,
        cur_sx: f32,
        cur_sy: f32,
    },
    Connect {
        from_idx: usize,
        cur_wx: f32,
        cur_wy: f32,
    },
}

#[derive(Clone, Copy)]
struct CachedEdgeGeom {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    highlighted: bool,
}

pub struct FlowCanvasView {
    pub document: FlowDocument,
    pub draft: FlowDraft,
    pub selected_ids: HashSet<String>,
    pub primary_selected: Option<String>,
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub show_minimap: bool,
    pub search_highlight: String,
    pub tokens: ThemeTokens,
    drag: Option<DragMode>,
    drag_orig_positions: Vec<(usize, f32, f32)>,
    canvas_bounds: Rc<RefCell<Bounds<Pixels>>>,
    edge_cache: Rc<RefCell<Vec<CachedEdgeGeom>>>,
    edge_cache_rev: u64,
    geometry_rev: u64,
    saved_geometry_rev: u64,
    /// CPU paint callback durations for the CURRENT graph / benchmark run (cleared on `set_draft`!).
    frame_times_ms: Rc<RefCell<Vec<f32>>>,
    /// Wall-clock interval between consecutive canvas paints (real frame presentation cadence).
    frame_intervals_ms: Rc<RefCell<Vec<f32>>>,
    /// Elapsed ms from last interactive input (`step_benchmark` / mouse / scroll) to paint completion.
    input_latencies_ms: Rc<RefCell<Vec<f32>>>,
    last_frame_at: Rc<RefCell<Option<Instant>>>,
    pending_input_at: Rc<RefCell<Option<Instant>>>,
    warmup_remaining: Rc<Cell<usize>>,
    warmup_discarded: Rc<Cell<usize>>,
    last_visible_nodes: Rc<Cell<usize>>,
    last_visible_edges: Rc<Cell<usize>>,
    last_paint_ms: Rc<Cell<f32>>,
    needs_fit: bool,
}

impl EventEmitter<FlowCanvasEvent> for FlowCanvasView {}

fn node_accent(kind: FlowNodeType, t: ThemeTokens) -> u32 {
    match kind {
        FlowNodeType::Model => t.teal,
        FlowNodeType::Switch
        | FlowNodeType::Condition
        | FlowNodeType::Rescue
        | FlowNodeType::Threshold => t.gold,
        FlowNodeType::Vote | FlowNodeType::Blend | FlowNodeType::Ensemble => t.purple,
        FlowNodeType::Input
        | FlowNodeType::Output
        | FlowNodeType::Preprocessing
        | FlowNodeType::FeatureSelection => t.brand,
    }
}

impl FlowCanvasView {
    pub fn new(draft: FlowDraft, tokens: ThemeTokens) -> Self {
        let mut doc = FlowDocument::new_from_template(crate::graph::FlowTemplate::DualBlend);
        doc.name = draft.name.clone();
        doc.graph = draft.clone();
        Self::from_document(doc, tokens)
    }

    pub fn from_document(document: FlowDocument, tokens: ThemeTokens) -> Self {
        let draft = document.graph.clone();
        let mut selected: HashSet<String> = document.selected_nodes.iter().cloned().collect();
        let primary = document
            .selected_nodes
            .first()
            .cloned()
            .or_else(|| draft.nodes.first().map(|n| n.id.clone()));
        if selected.is_empty()
            && let Some(id) = &primary
        {
            selected.insert(id.clone());
        }
        let vp = document.viewport;
        let dirty = document.is_dirty();
        let geom_rev = if dirty { 2 } else { 1 };
        Self {
            document,
            draft,
            selected_ids: selected,
            primary_selected: primary,
            zoom: vp.zoom.clamp(0.12, 2.0),
            pan_x: vp.pan_x,
            pan_y: vp.pan_y,
            show_minimap: true,
            search_highlight: String::new(),
            tokens,
            drag: None,
            drag_orig_positions: Vec::new(),
            canvas_bounds: Rc::new(RefCell::new(Bounds::default())),
            edge_cache: Rc::new(RefCell::new(Vec::new())),
            edge_cache_rev: 0,
            geometry_rev: geom_rev,
            saved_geometry_rev: 1,
            frame_times_ms: Rc::new(RefCell::new(Vec::with_capacity(512))),
            frame_intervals_ms: Rc::new(RefCell::new(Vec::with_capacity(512))),
            input_latencies_ms: Rc::new(RefCell::new(Vec::with_capacity(512))),
            last_frame_at: Rc::new(RefCell::new(None)),
            pending_input_at: Rc::new(RefCell::new(None)),
            warmup_remaining: Rc::new(Cell::new(0)),
            warmup_discarded: Rc::new(Cell::new(0)),
            last_visible_nodes: Rc::new(Cell::new(0)),
            last_visible_edges: Rc::new(Cell::new(0)),
            last_paint_ms: Rc::new(Cell::new(0.0)),
            needs_fit: true,
        }
    }

    pub fn set_tokens(&mut self, tokens: ThemeTokens) {
        self.tokens = tokens;
    }

    pub fn is_dirty(&self) -> bool {
        self.geometry_rev != self.saved_geometry_rev || self.document.is_dirty()
    }

    pub fn mark_saved(&mut self) {
        self.saved_geometry_rev = self.geometry_rev;
        self.document.saved_revision = self.document.revision;
    }

    pub fn mark_dirty(&mut self) {
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.document.mark_dirty();
    }

    pub fn mark_dirty_and_emit(&mut self, cx: &mut Context<Self>) {
        self.mark_dirty();
        cx.emit(FlowCanvasEvent::GraphModified);
        cx.notify();
    }

    /// Snapshots the live canvas state (graph, viewport, selection, metadata) into a `FlowDocument`.
    pub fn snapshot_document(&mut self) -> FlowDocument {
        self.document.graph = self.draft.clone();
        if !self.draft.name.trim().is_empty() {
            self.document.name = self.draft.name.clone();
        }
        self.document.viewport = FlowViewportState {
            zoom: self.zoom,
            pan_x: self.pan_x,
            pan_y: self.pan_y,
        };
        let mut sel: Vec<String> = self.selected_ids.iter().cloned().collect();
        if let Some(p) = &self.primary_selected {
            sel.retain(|s| s != p);
            sel.insert(0, p.clone());
        }
        self.document.selected_nodes = sel;
        self.document.clone()
    }

    /// Loads a `FlowDocument` (saved or recovered) into the canvas, preserving `document_id`,
    /// `saved_path`, `viewport`, and dirty state!
    pub fn load_document(&mut self, doc: FlowDocument, fit: bool, cx: &mut Context<Self>) {
        let dirty = doc.is_dirty();
        let vp = doc.viewport;
        self.draft = doc.graph.clone();
        self.selected_ids = doc.selected_nodes.iter().cloned().collect();
        self.primary_selected = doc
            .selected_nodes
            .first()
            .cloned()
            .or_else(|| self.draft.nodes.first().map(|n| n.id.clone()));
        if self.selected_ids.is_empty()
            && let Some(id) = &self.primary_selected
        {
            self.selected_ids.insert(id.clone());
        }
        self.zoom = vp.zoom.clamp(0.12, 2.0);
        self.pan_x = vp.pan_x;
        self.pan_y = vp.pan_y;
        self.document = doc;
        self.needs_fit = fit;
        self.reset_frame_stats();
        self.geometry_rev = self.geometry_rev.wrapping_add(1);
        self.saved_geometry_rev = if dirty {
            self.geometry_rev.wrapping_sub(1)
        } else {
            self.geometry_rev
        };
        cx.emit(FlowCanvasEvent::SelectionChanged(
            self.primary_selected.clone(),
        ));
        cx.notify();
    }

    pub fn reset_view(&mut self, cx: &mut Context<Self>) {
        self.zoom = 0.85;
        self.pan_x = 32.0;
        self.pan_y = 24.0;
        self.needs_fit = false;
        cx.notify();
    }

    /// Resets all frame timing buffers so each scale / benchmark run is 100% independent.
    pub fn reset_frame_stats(&mut self) {
        self.frame_times_ms.borrow_mut().clear();
        self.frame_intervals_ms.borrow_mut().clear();
        self.input_latencies_ms.borrow_mut().clear();
        *self.last_frame_at.borrow_mut() = None;
        *self.pending_input_at.borrow_mut() = None;
        self.warmup_remaining.set(0);
        self.warmup_discarded.set(0);
        self.last_paint_ms.set(0.0);
    }

    /// Starts a clean independent benchmark measurement run, discarding `warmup_frames` first.
    pub fn begin_benchmark_run(&mut self, warmup_frames: usize) {
        self.reset_frame_stats();
        self.warmup_remaining.set(warmup_frames);
    }

    pub fn set_draft(&mut self, draft: FlowDraft, cx: &mut Context<Self>) {
        let mut doc = FlowDocument::new_from_template(crate::graph::FlowTemplate::DualBlend);
        doc.name = draft.name.clone();
        doc.graph = draft;
        self.load_document(doc, true, cx);
    }

    pub fn focus_node(&mut self, node_id: &str, cx: &mut Context<Self>) {
        let Some(node) = self.draft.nodes.iter().find(|n| n.id == node_id) else {
            return;
        };
        let b = *self.canvas_bounds.borrow();
        let vw = f32::from(b.size.width).max(400.0);
        let vh = f32::from(b.size.height).max(300.0);
        self.zoom = self.zoom.max(0.75);
        self.pan_x = vw * 0.5 - (node.x + NODE_WIDTH * 0.5) * self.zoom;
        self.pan_y = vh * 0.5 - (node.y + NODE_HEIGHT * 0.5) * self.zoom;
        self.selected_ids.clear();
        self.selected_ids.insert(node_id.to_owned());
        self.primary_selected = Some(node_id.to_owned());
        cx.emit(FlowCanvasEvent::SelectionChanged(
            self.primary_selected.clone(),
        ));
        cx.notify();
    }

    pub fn fit_to_view(&mut self, cx: &mut Context<Self>) {
        self.needs_fit = true;
        cx.notify();
    }

    pub fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        self.zoom = (self.zoom * factor).clamp(0.12, 2.0);
        cx.notify();
    }

    pub fn step_benchmark(
        &mut self,
        zoom_mul: f32,
        dx: f32,
        dy: f32,
        drag_first: bool,
        cx: &mut Context<Self>,
    ) {
        *self.pending_input_at.borrow_mut() = Some(Instant::now());
        self.zoom = (self.zoom * zoom_mul).clamp(0.12, 2.0);
        self.pan_x += dx;
        self.pan_y += dy;
        if drag_first && let Some(n) = self.draft.nodes.first_mut() {
            n.x += 12.0;
            n.y += 8.0;
            self.mark_dirty();
        }
        cx.notify();
    }

    pub fn frame_stats_ms(&self) -> (f32, f32, f32, usize) {
        let p = PercentilesMs::from_samples(&self.frame_times_ms.borrow());
        (p.p50, p.p95, p.p99, p.sample_count)
    }

    pub fn bench_snapshot(&self) -> CanvasBenchSnapshot {
        let cpu_paint = PercentilesMs::from_samples(&self.frame_times_ms.borrow());
        let intervals_borrow = self.frame_intervals_ms.borrow();
        let frame_interval = PercentilesMs::from_samples(&intervals_borrow);
        let input_latency = PercentilesMs::from_samples(&self.input_latencies_ms.borrow());
        let long_frames = intervals_borrow.iter().filter(|&&dt| dt > 16.7).count();
        let dropped_frames = intervals_borrow.iter().filter(|&&dt| dt > 33.3).count();
        let effective_cadence_fps = if frame_interval.p50 > 0.01 {
            (1000.0 / frame_interval.p50).min(240.0)
        } else {
            0.0
        };
        let b = *self.canvas_bounds.borrow();
        CanvasBenchSnapshot {
            total_nodes: self.draft.nodes.len(),
            total_edges: self.edge_cache.borrow().len(),
            visible_nodes: self.last_visible_nodes.get(),
            visible_edges: self.last_visible_edges.get(),
            viewport_width_px: f32::from(b.size.width),
            viewport_height_px: f32::from(b.size.height),
            zoom: self.zoom,
            warmup_discarded: self.warmup_discarded.get(),
            cpu_paint_callback_ms: cpu_paint,
            frame_interval_ms: frame_interval,
            input_to_paint_ms: input_latency,
            effective_cadence_fps,
            long_frames_over_16_7ms: long_frames,
            dropped_frames_over_33_3ms: dropped_frames,
            timing_note: "cpuPaintCallbackMs 為 Rust GPUI 繪圖回呼耗時；frameIntervalMs 為相鄰實測畫面更新間隔；獨立 GPU Present 時間須搭配 PresentMon/ETW 驗證。".into(),
        }
    }

    pub fn last_paint_ms(&self) -> f32 {
        self.last_paint_ms.get()
    }

    fn rebuild_edge_cache_if_needed(&mut self) {
        if self.edge_cache_rev == self.geometry_rev {
            return;
        }
        let by_id: HashMap<&str, usize> = self
            .draft
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.as_str(), i))
            .collect();
        let mut edges = Vec::with_capacity(self.draft.nodes.len() * 2);
        for to_node in &self.draft.nodes {
            for src_id in &to_node.inputs {
                if let Some(&from_idx) = by_id.get(src_id.as_str()) {
                    let from_node = &self.draft.nodes[from_idx];
                    let x1 = from_node.x + NODE_WIDTH * 0.5;
                    let y1 = from_node.y + NODE_HEIGHT;
                    let x2 = to_node.x + NODE_WIDTH * 0.5;
                    let y2 = to_node.y;
                    edges.push(CachedEdgeGeom {
                        x1,
                        y1,
                        x2,
                        y2,
                        min_x: x1.min(x2),
                        max_x: x1.max(x2),
                        min_y: y1.min(y2),
                        max_y: y1.max(y2),
                        highlighted: from_node.highlighted && to_node.highlighted,
                    });
                }
            }
        }
        *self.edge_cache.borrow_mut() = edges;
        self.edge_cache_rev = self.geometry_rev;
    }

    fn apply_fit(&mut self, width: f32, height: f32) {
        if self.draft.nodes.is_empty() || width < 60.0 || height < 60.0 {
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for n in &self.draft.nodes {
            min_x = min_x.min(n.x);
            min_y = min_y.min(n.y);
            max_x = max_x.max(n.x + NODE_WIDTH);
            max_y = max_y.max(n.y + NODE_HEIGHT);
        }
        let gw = (max_x - min_x).max(200.0);
        let gh = (max_y - min_y).max(200.0);
        let zx = (width - 48.0) / gw;
        let zy = (height - 48.0) / gh;
        let z = zx.min(zy).clamp(0.14, 1.0);
        self.zoom = z;
        self.pan_x = (width - gw * z) * 0.5 - min_x * z;
        self.pan_y = ((height - gh * z) * 0.5 - min_y * z).max(18.0 - min_y * z);
        self.needs_fit = false;
    }

    fn screen_to_world(&self, px_x: f32, px_y: f32) -> (f32, f32, f32, f32) {
        let b = *self.canvas_bounds.borrow();
        let sx = px_x - f32::from(b.origin.x);
        let sy = px_y - f32::from(b.origin.y);
        let wx = (sx - self.pan_x) / self.zoom;
        let wy = (sy - self.pan_y) / self.zoom;
        (wx, wy, sx, sy)
    }

    fn hit_output_port(&self, wx: f32, wy: f32) -> Option<usize> {
        let r = 14.0 / self.zoom.max(0.4);
        for (i, n) in self.draft.nodes.iter().enumerate().rev() {
            if n.kind == FlowNodeType::Output {
                continue;
            }
            let px_c = n.x + NODE_WIDTH * 0.5;
            let py_c = n.y + NODE_HEIGHT;
            if (wx - px_c).hypot(wy - py_c) <= r {
                return Some(i);
            }
        }
        None
    }

    fn hit_node(&self, wx: f32, wy: f32) -> Option<usize> {
        for (i, n) in self.draft.nodes.iter().enumerate().rev() {
            if wx >= n.x && wx <= n.x + NODE_WIDTH && wy >= n.y && wy <= n.y + NODE_HEIGHT {
                return Some(i);
            }
        }
        None
    }

    fn on_mouse_down(&mut self, e: &MouseDownEvent, _w: &mut Window, cx: &mut Context<Self>) {
        if e.button != MouseButton::Left {
            return;
        }
        let (wx, wy, sx, sy) =
            self.screen_to_world(f32::from(e.position.x), f32::from(e.position.y));

        // 1. Check bottom output port for drag-to-connect wiring
        if let Some(from_idx) = self.hit_output_port(wx, wy) {
            self.drag = Some(DragMode::Connect {
                from_idx,
                cur_wx: wx,
                cur_wy: wy,
            });
            cx.notify();
            return;
        }

        // 2. Check node card hit (Shift toggles multi-select)
        if let Some(idx) = self.hit_node(wx, wy) {
            let hit_id = self.draft.nodes[idx].id.clone();
            if e.modifiers.shift {
                if !self.selected_ids.remove(&hit_id) {
                    self.selected_ids.insert(hit_id.clone());
                }
            } else if !self.selected_ids.contains(&hit_id) {
                self.selected_ids.clear();
                self.selected_ids.insert(hit_id.clone());
            }
            self.primary_selected = Some(hit_id);
            self.drag_orig_positions = self
                .draft
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| self.selected_ids.contains(&n.id))
                .map(|(i, n)| (i, n.x, n.y))
                .collect();
            self.draft.snapshot_undo();
            self.drag = Some(DragMode::Nodes {
                start_wx: wx,
                start_wy: wy,
            });
            cx.emit(FlowCanvasEvent::SelectionChanged(
                self.primary_selected.clone(),
            ));
            cx.notify();
            return;
        }

        // 3. Shift + drag on empty canvas => Box Select; otherwise Pan
        if e.modifiers.shift {
            self.drag = Some(DragMode::BoxSelect {
                start_sx: sx,
                start_sy: sy,
                cur_sx: sx,
                cur_sy: sy,
            });
        } else {
            self.drag = Some(DragMode::Pan {
                start_sx: sx,
                start_sy: sy,
                orig_pan_x: self.pan_x,
                orig_pan_y: self.pan_y,
            });
        }
        cx.notify();
    }

    fn on_mouse_move(&mut self, e: &MouseMoveEvent, _w: &mut Window, cx: &mut Context<Self>) {
        let Some(mode) = self.drag else {
            return;
        };
        if !e.dragging() {
            self.drag = None;
            return;
        }
        let (wx, wy, sx, sy) =
            self.screen_to_world(f32::from(e.position.x), f32::from(e.position.y));
        match mode {
            DragMode::Pan {
                start_sx,
                start_sy,
                orig_pan_x,
                orig_pan_y,
            } => {
                self.pan_x = orig_pan_x + (sx - start_sx);
                self.pan_y = orig_pan_y + (sy - start_sy);
            }
            DragMode::Nodes { start_wx, start_wy } => {
                let dx = wx - start_wx;
                let dy = wy - start_wy;
                for &(idx, ox, oy) in &self.drag_orig_positions {
                    let (nx, ny) = self.draft.maybe_snap(ox + dx, oy + dy);
                    if let Some(n) = self.draft.nodes.get_mut(idx) {
                        n.x = nx;
                        n.y = ny;
                    }
                }
                self.mark_dirty();
            }
            DragMode::BoxSelect {
                start_sx, start_sy, ..
            } => {
                self.drag = Some(DragMode::BoxSelect {
                    start_sx,
                    start_sy,
                    cur_sx: sx,
                    cur_sy: sy,
                });
            }
            DragMode::Connect { from_idx, .. } => {
                self.drag = Some(DragMode::Connect {
                    from_idx,
                    cur_wx: wx,
                    cur_wy: wy,
                });
            }
        }
        cx.notify();
    }

    fn on_mouse_up(&mut self, e: &MouseUpEvent, _w: &mut Window, cx: &mut Context<Self>) {
        let Some(mode) = self.drag.take() else {
            return;
        };
        let (wx, wy, _, _) = self.screen_to_world(f32::from(e.position.x), f32::from(e.position.y));
        match mode {
            DragMode::Nodes { .. } => {
                cx.emit(FlowCanvasEvent::GraphModified);
            }
            DragMode::BoxSelect {
                start_sx,
                start_sy,
                cur_sx,
                cur_sy,
            } => {
                let min_wx = (start_sx.min(cur_sx) - self.pan_x) / self.zoom;
                let max_wx = (start_sx.max(cur_sx) - self.pan_x) / self.zoom;
                let min_wy = (start_sy.min(cur_sy) - self.pan_y) / self.zoom;
                let max_wy = (start_sy.max(cur_sy) - self.pan_y) / self.zoom;
                self.selected_ids.clear();
                for n in &self.draft.nodes {
                    if n.x + NODE_WIDTH >= min_wx
                        && n.x <= max_wx
                        && n.y + NODE_HEIGHT >= min_wy
                        && n.y <= max_wy
                    {
                        self.selected_ids.insert(n.id.clone());
                    }
                }
                self.primary_selected = self.selected_ids.iter().next().cloned();
                cx.emit(FlowCanvasEvent::SelectionChanged(
                    self.primary_selected.clone(),
                ));
            }
            DragMode::Connect { from_idx, .. } => {
                if let Some(to_idx) = self.hit_node(wx, wy)
                    && let (Some(from_id), Some(to_id)) = (
                        self.draft.nodes.get(from_idx).map(|n| n.id.clone()),
                        self.draft.nodes.get(to_idx).map(|n| n.id.clone()),
                    )
                    && self.draft.connect(&from_id, &to_id).is_ok()
                {
                    self.mark_dirty();
                    cx.emit(FlowCanvasEvent::GraphModified);
                }
            }
            DragMode::Pan { .. } => {}
        }
        cx.notify();
    }

    fn on_scroll_wheel(&mut self, e: &ScrollEvent, _w: &mut Window, cx: &mut Context<Self>) {
        let delta_y = match e.delta {
            ScrollDelta::Lines(pt) => pt.y,
            ScrollDelta::Pixels(pt) => f32::from(pt.y) / 24.0,
        };
        let (_, _, sx, sy) = self.screen_to_world(f32::from(e.position.x), f32::from(e.position.y));
        let factor = if delta_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
        let old_z = self.zoom;
        let next_z = (old_z * factor).clamp(0.12, 2.0);
        self.pan_x = sx - ((sx - self.pan_x) / old_z) * next_z;
        self.pan_y = sy - ((sy - self.pan_y) / old_z) * next_z;
        self.zoom = next_z;
        cx.notify();
    }
}

impl Render for FlowCanvasView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let cur_bounds = *self.canvas_bounds.borrow();
        let vw = f32::from(cur_bounds.size.width);
        let vh = f32::from(cur_bounds.size.height);
        if self.needs_fit && vw > 60.0 && vh > 60.0 {
            self.apply_fit(vw, vh);
        }
        self.rebuild_edge_cache_if_needed();

        let zoom = self.zoom;
        let pan_x = self.pan_x;
        let pan_y = self.pan_y;
        let t = self.tokens;
        let show_minimap = self.show_minimap;
        let bounds_slot = self.canvas_bounds.clone();
        let edges_rc = self.edge_cache.clone();
        let frame_times_rc = self.frame_times_ms.clone();
        let frame_intervals_rc = self.frame_intervals_ms.clone();
        let input_latencies_rc = self.input_latencies_ms.clone();
        let last_frame_rc = self.last_frame_at.clone();
        let pending_input_rc = self.pending_input_at.clone();
        let warmup_rem_rc = self.warmup_remaining.clone();
        let warmup_disc_rc = self.warmup_discarded.clone();
        let last_vis_nodes_rc = self.last_visible_nodes.clone();
        let last_vis_edges_rc = self.last_visible_edges.clone();
        let last_paint_rc = self.last_paint_ms.clone();
        let search_needle = self.search_highlight.trim().to_lowercase();
        let selected_ids = self.selected_ids.clone();
        let drag_mode = self.drag;

        // Lightweight viewport-only node descriptors for the paint closure (avoids cloning full strings for culled nodes!)
        let min_wx = -pan_x / zoom - NODE_WIDTH - 40.0;
        let max_wx = (vw.max(1200.0) - pan_x) / zoom + 40.0;
        let min_wy = -pan_y / zoom - NODE_HEIGHT - 40.0;
        let max_wy = (vh.max(800.0) - pan_y) / zoom + 40.0;

        type VisibleNodeItem = (f32, f32, u32, bool, bool, bool, SharedString, SharedString);
        let visible_nodes: Vec<VisibleNodeItem> = self
            .draft
            .nodes
            .iter()
            .filter(|n| n.x >= min_wx && n.x <= max_wx && n.y >= min_wy && n.y <= max_wy)
            .map(|n| {
                let is_sel = selected_ids.contains(&n.id);
                let is_match = !search_needle.is_empty()
                    && (n.id.to_lowercase().contains(&search_needle)
                        || n.kind.label_zh().to_lowercase().contains(&search_needle)
                        || n.subtitle().to_lowercase().contains(&search_needle));
                let title = if zoom >= 0.36 {
                    SharedString::from(format!("{} · {}", n.id, n.kind.label_zh()))
                } else {
                    SharedString::default()
                };
                let sub = if zoom >= 0.45 {
                    SharedString::from(n.subtitle())
                } else {
                    SharedString::default()
                };
                (
                    n.x,
                    n.y,
                    node_accent(n.kind, t),
                    is_sel,
                    n.highlighted,
                    is_match,
                    title,
                    sub,
                )
            })
            .collect();

        // Compact minimap points (x, y, highlighted)
        let minimap_pts: Vec<(f32, f32, bool)> = if show_minimap {
            self.draft
                .nodes
                .iter()
                .map(|n| (n.x, n.y, n.highlighted || selected_ids.contains(&n.id)))
                .collect()
        } else {
            Vec::new()
        };

        let wire_preview = match drag_mode {
            Some(DragMode::Connect {
                from_idx,
                cur_wx,
                cur_wy,
            }) => self
                .draft
                .nodes
                .get(from_idx)
                .map(|n| (n.x + NODE_WIDTH * 0.5, n.y + NODE_HEIGHT, cur_wx, cur_wy)),
            _ => None,
        };
        let box_rect = match drag_mode {
            Some(DragMode::BoxSelect {
                start_sx,
                start_sy,
                cur_sx,
                cur_sy,
            }) => Some((start_sx, start_sy, cur_sx, cur_sy)),
            _ => None,
        };

        div()
            .id("esur-flow-canvas-host")
            .size_full()
            .min_h(px(420.0))
            .rounded(px(10.0))
            .border_1()
            .border_color(c(t.line))
            .bg(c(t.subtle))
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_scroll(cx.listener(Self::on_scroll_wheel))
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        *bounds_slot.borrow_mut() = bounds;
                    },
                    move |bounds, _, window, cx| {
                        let t0 = Instant::now();
                        let ox = f32::from(bounds.origin.x);
                        let oy = f32::from(bounds.origin.y);
                        let w = f32::from(bounds.size.width);
                        let h = f32::from(bounds.size.height);

                        let mut vis_edge_count = 0usize;

                        window.with_content_mask(Some(ContentMask { bounds }), |window| {
                            // 1. Subtle dot grid when zoomed in (LOD)
                            let step = GRID_STEP * zoom;
                            if step >= 10.0 {
                                let start_x = ((pan_x % step) + step) % step;
                                let start_y = ((pan_y % step) + step) % step;
                                let mut gx = start_x;
                                while gx < w {
                                    let mut gy = start_y;
                                    while gy < h {
                                        window.paint_quad(quad(
                                            Bounds::new(
                                                point(px(ox + gx), px(oy + gy)),
                                                size(px(1.5), px(1.5)),
                                            ),
                                            px(0.0),
                                            c(t.line),
                                            px(0.0),
                                            c(t.line),
                                            BorderStyle::Solid,
                                        ));
                                        gy += step;
                                    }
                                    gx += step;
                                }
                            }

                            // 2. Viewport-culled cached edges (batched into 2 GPU PathBuilder calls!)
                            let vis_min_x = -pan_x / zoom - 40.0;
                            let vis_max_x = (w - pan_x) / zoom + 40.0;
                            let vis_min_y = -pan_y / zoom - 40.0;
                            let vis_max_y = (h - pan_y) / zoom + 40.0;

                            let edges_borrow = edges_rc.borrow();
                            let mut pb_norm = PathBuilder::stroke(px((1.5 * zoom).clamp(0.8, 2.2)));
                            let mut pb_hi = PathBuilder::stroke(px((2.6 * zoom).clamp(1.4, 3.6)));
                            let mut any_norm = false;
                            let mut any_hi = false;
                            let use_straight_lod = zoom < 0.25 && edges_borrow.len() > 600;

                            for e in edges_borrow.iter() {
                                if e.max_x < vis_min_x
                                    || e.min_x > vis_max_x
                                    || e.max_y < vis_min_y
                                    || e.min_y > vis_max_y
                                {
                                    continue;
                                }
                                vis_edge_count += 1;
                                let sx1 = ox + pan_x + e.x1 * zoom;
                                let sy1 = oy + pan_y + e.y1 * zoom;
                                let sx2 = ox + pan_x + e.x2 * zoom;
                                let sy2 = oy + pan_y + e.y2 * zoom;
                                let pb = if e.highlighted {
                                    any_hi = true;
                                    &mut pb_hi
                                } else {
                                    any_norm = true;
                                    &mut pb_norm
                                };
                                pb.move_to(point(px(sx1), px(sy1)));
                                if use_straight_lod {
                                    pb.line_to(point(px(sx2), px(sy2)));
                                } else {
                                    let dy = ((sy2 - sy1).abs() * 0.5).max(16.0 * zoom);
                                    pb.cubic_bezier_to(
                                        point(px(sx2), px(sy2)),
                                        point(px(sx1), px(sy1 + dy)),
                                        point(px(sx2), px(sy2 - dy)),
                                    );
                                }
                            }
                            if any_norm && let Ok(path) = pb_norm.build() {
                                window.paint_path(path, hsla(163.0 / 360.0, 0.12, 0.44, 0.55));
                            }
                            if any_hi && let Ok(path) = pb_hi.build() {
                                window.paint_path(path, c(t.teal));
                            }

                            // Active drag-to-connect preview wire
                            if let Some((x1, y1, x2, y2)) = wire_preview {
                                let mut pb = PathBuilder::stroke(px(2.2));
                                pb.move_to(point(
                                    px(ox + pan_x + x1 * zoom),
                                    px(oy + pan_y + y1 * zoom),
                                ));
                                pb.line_to(point(
                                    px(ox + pan_x + x2 * zoom),
                                    px(oy + pan_y + y2 * zoom),
                                ));
                                if let Ok(p) = pb.build() {
                                    window.paint_path(p, c(t.brand));
                                }
                            }

                            // 3. Viewport-culled node cards + LOD text & ports
                            let nw = NODE_WIDTH * zoom;
                            let nh = NODE_HEIGHT * zoom;
                            let radius_px = (9.0 * zoom).clamp(2.0, 11.0);

                            for (nx, ny, accent, is_sel, is_hi, is_match, title, sub) in
                                &visible_nodes
                            {
                                let sx = ox + pan_x + nx * zoom;
                                let sy = oy + pan_y + ny * zoom;
                                let border_col = if *is_sel || *is_match {
                                    t.brand
                                } else if *is_hi {
                                    t.teal
                                } else {
                                    t.line
                                };
                                let bg_col = if *is_sel { t.brand_pale } else { t.surface };
                                let card_bounds =
                                    Bounds::new(point(px(sx), px(sy)), size(px(nw), px(nh)));
                                window.paint_quad(quad(
                                    card_bounds,
                                    px(radius_px),
                                    c(bg_col),
                                    px(if *is_sel || *is_match { 2.0 } else { 1.0 }),
                                    c(border_col),
                                    BorderStyle::Solid,
                                ));
                                // Top accent stripe
                                window.paint_quad(quad(
                                    Bounds::new(
                                        point(px(sx + 1.0), px(sy + 1.0)),
                                        size(
                                            px((nw - 2.0).max(1.0)),
                                            px((3.5 * zoom).clamp(1.5, 4.5)),
                                        ),
                                    ),
                                    px(1.0),
                                    c(*accent),
                                    px(0.0),
                                    c(*accent),
                                    BorderStyle::Solid,
                                ));

                                // Input/Output ports when zoomed >= 0.45
                                if zoom >= 0.45 {
                                    let pr = (5.0 * zoom).clamp(3.0, 6.0);
                                    for py_off in [0.0, nh] {
                                        window.paint_quad(quad(
                                            Bounds::new(
                                                point(px(sx + nw * 0.5 - pr), px(sy + py_off - pr)),
                                                size(px(pr * 2.0), px(pr * 2.0)),
                                            ),
                                            px(pr),
                                            c(t.surface),
                                            px(1.5),
                                            c(*accent),
                                            BorderStyle::Solid,
                                        ));
                                    }
                                }

                                // LOD text layout (skipped completely when zoomed out!)
                                if !title.is_empty() {
                                    window.with_content_mask(
                                        Some(ContentMask {
                                            bounds: card_bounds,
                                        }),
                                        |window| {
                                            let fs_title = (12.0 * zoom).clamp(8.5, 14.0);
                                            let r1 = TextRun {
                                                len: title.len(),
                                                font: font(FONT_UI),
                                                color: c(t.ink).into(),
                                                background_color: None,
                                                underline: None,
                                                strikethrough: None,
                                            };
                                            let s1 = window.text_system().shape_line(
                                                title.clone(),
                                                px(fs_title),
                                                &[r1],
                                                None,
                                            );
                                            let _ = s1.paint(
                                                point(px(sx + 9.0 * zoom), px(sy + 11.0 * zoom)),
                                                px(fs_title * 1.3),
                                                TextAlign::Left,
                                                None,
                                                window,
                                                cx,
                                            );
                                            if !sub.is_empty() {
                                                let fs_sub = (10.5 * zoom).clamp(8.0, 12.0);
                                                let r2 = TextRun {
                                                    len: sub.len(),
                                                    font: font(FONT_UI),
                                                    color: c(t.muted).into(),
                                                    background_color: None,
                                                    underline: None,
                                                    strikethrough: None,
                                                };
                                                let s2 = window.text_system().shape_line(
                                                    sub.clone(),
                                                    px(fs_sub),
                                                    &[r2],
                                                    None,
                                                );
                                                let _ = s2.paint(
                                                    point(
                                                        px(sx + 9.0 * zoom),
                                                        px(sy + 33.0 * zoom),
                                                    ),
                                                    px(fs_sub * 1.3),
                                                    TextAlign::Left,
                                                    None,
                                                    window,
                                                    cx,
                                                );
                                            }
                                        },
                                    );
                                }
                            }

                            // 4. Marquee box selection overlay
                            if let Some((x0, y0, x1, y1)) = box_rect {
                                let bx = ox + x0.min(x1);
                                let by = oy + y0.min(y1);
                                let bw = (x1 - x0).abs();
                                let bh = (y1 - y0).abs();
                                window.paint_quad(quad(
                                    Bounds::new(point(px(bx), px(by)), size(px(bw), px(bh))),
                                    px(2.0),
                                    hsla(169.0 / 360.0, 0.47, 0.28, 0.14),
                                    px(1.5),
                                    c(t.brand),
                                    BorderStyle::Solid,
                                ));
                            }

                            // 5. Minimap overlay in bottom-right corner
                            if show_minimap && !minimap_pts.is_empty() && w > 280.0 && h > 180.0 {
                                let mw = 148.0f32;
                                let mh = 96.0f32;
                                let mx = ox + w - mw - 12.0;
                                let my = oy + h - mh - 12.0;
                                window.paint_quad(quad(
                                    Bounds::new(point(px(mx), px(my)), size(px(mw), px(mh))),
                                    px(6.0),
                                    c(t.surface),
                                    px(1.0),
                                    c(t.line),
                                    BorderStyle::Solid,
                                ));
                                let mut min_x = f32::INFINITY;
                                let mut min_y = f32::INFINITY;
                                let mut max_x = f32::NEG_INFINITY;
                                let mut max_y = f32::NEG_INFINITY;
                                for &(x, y, _) in &minimap_pts {
                                    min_x = min_x.min(x);
                                    min_y = min_y.min(y);
                                    max_x = max_x.max(x + NODE_WIDTH);
                                    max_y = max_y.max(y + NODE_HEIGHT);
                                }
                                let span_x = (max_x - min_x).max(200.0);
                                let span_y = (max_y - min_y).max(200.0);
                                let scale = ((mw - 12.0) / span_x).min((mh - 12.0) / span_y);
                                for &(x, y, hi) in &minimap_pts {
                                    let dx = mx + 6.0 + (x - min_x) * scale;
                                    let dy = my + 6.0 + (y - min_y) * scale;
                                    window.paint_quad(quad(
                                        Bounds::new(point(px(dx), px(dy)), size(px(3.5), px(2.5))),
                                        px(1.0),
                                        c(if hi { t.brand } else { t.muted }),
                                        px(0.0),
                                        c(if hi { t.brand } else { t.muted }),
                                        BorderStyle::Solid,
                                    ));
                                }
                            }
                        });

                        let paint_end = Instant::now();
                        let paint_ms = paint_end.duration_since(t0).as_secs_f32() * 1000.0;
                        last_paint_rc.set(paint_ms);
                        last_vis_nodes_rc.set(visible_nodes.len());
                        last_vis_edges_rc.set(vis_edge_count);

                        let rem = warmup_rem_rc.get();
                        if rem > 0 {
                            warmup_rem_rc.set(rem - 1);
                            warmup_disc_rc.set(warmup_disc_rc.get() + 1);
                            *last_frame_rc.borrow_mut() = Some(paint_end);
                            let _ = pending_input_rc.borrow_mut().take();
                        } else {
                            {
                                let mut hist = frame_times_rc.borrow_mut();
                                if hist.len() >= 2048 {
                                    hist.remove(0);
                                }
                                hist.push(paint_ms);
                            }
                            {
                                let mut last_at = last_frame_rc.borrow_mut();
                                if let Some(prev) = *last_at {
                                    let dt_ms =
                                        paint_end.duration_since(prev).as_secs_f32() * 1000.0;
                                    // Filter out multi-second idle pauses between separate user sessions
                                    if dt_ms < 2000.0 {
                                        let mut iv = frame_intervals_rc.borrow_mut();
                                        if iv.len() >= 2048 {
                                            iv.remove(0);
                                        }
                                        iv.push(dt_ms);
                                    }
                                }
                                *last_at = Some(paint_end);
                            }
                            if let Some(in_at) = pending_input_rc.borrow_mut().take() {
                                let lat_ms = paint_end.duration_since(in_at).as_secs_f32() * 1000.0;
                                let mut lat = input_latencies_rc.borrow_mut();
                                if lat.len() >= 2048 {
                                    lat.remove(0);
                                }
                                lat.push(lat_ms);
                            }
                        }
                    },
                )
                .size_full(),
            )
    }
}
