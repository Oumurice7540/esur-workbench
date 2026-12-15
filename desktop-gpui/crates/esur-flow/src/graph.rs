//! Formal Visual Flow Editor DAG model, validation (cycles, arity, semantic type checking,
//! 40-node / 8-model constraints matching `esur_desktop/model_runtime/flow.py`), Undo/Redo,
//! Copy/Paste, Multi-Select, Snap-to-Grid, Auto-Layout, and 100/500/1000/2000 stress DAG generator.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const NODE_WIDTH: f32 = 192.0;
pub const NODE_HEIGHT: f32 = 68.0;
pub const GRID_STEP: f32 = 18.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FlowNodeType {
    Input,
    Preprocessing,
    FeatureSelection,
    Condition,
    Switch,
    Model,
    Ensemble,
    Blend,
    Vote,
    Threshold,
    Rescue,
    Output,
}

impl FlowNodeType {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Input => "輸入資料",
            Self::Preprocessing => "資料前處理",
            Self::FeatureSelection => "特徵選取",
            Self::Condition => "條件判斷",
            Self::Switch => "條件分流",
            Self::Model => "模型",
            Self::Ensemble => "模型融合",
            Self::Blend => "加權融合",
            Self::Vote => "投票",
            Self::Threshold => "分類門檻",
            Self::Rescue => "陰性救援",
            Self::Output => "最終輸出",
        }
    }

    pub fn backend_type(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Preprocessing | Self::FeatureSelection | Self::Condition | Self::Switch => {
                "switch"
            }
            Self::Model => "model",
            Self::Ensemble | Self::Blend => "blend",
            Self::Vote => "vote",
            Self::Threshold => "threshold",
            Self::Rescue => "rescue",
            Self::Output => "output",
        }
    }

    pub fn expected_arity(self) -> usize {
        match self {
            Self::Input => 0,
            Self::Model
            | Self::Preprocessing
            | Self::FeatureSelection
            | Self::Threshold
            | Self::Output => 1,
            Self::Condition
            | Self::Switch
            | Self::Ensemble
            | Self::Blend
            | Self::Vote
            | Self::Rescue => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SwitchOp {
    Lab,
    Present,
    Eq,
    Gte,
    Lt,
    In,
}

impl SwitchOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lab => "lab",
            Self::Present => "present",
            Self::Eq => "eq",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::In => "in",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FlowNode {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: FlowNodeType,
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub weight: Option<f64>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub op: Option<SwitchOp>,
    #[serde(default)]
    pub field: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub highlighted: bool,
    #[serde(default)]
    pub stage_note: Option<String>,
}

impl FlowNode {
    pub fn subtitle(&self) -> String {
        if let Some(n) = &self.stage_note
            && !n.is_empty()
        {
            return n.clone();
        }
        match self.kind {
            FlowNodeType::Input => "共用原始輸入欄位".into(),
            FlowNodeType::Preprocessing => "欄位解析與缺值保護".into(),
            FlowNodeType::FeatureSelection => "特徵集合篩選".into(),
            FlowNodeType::Model => self
                .name
                .clone()
                .or_else(|| self.model_id.clone())
                .unwrap_or_else(|| "尚未指定本機模型".into()),
            FlowNodeType::Blend | FlowNodeType::Ensemble => {
                let w = self.weight.unwrap_or(0.5);
                format!("權重 {:.0}% / {:.0}%", w * 100.0, (1.0 - w) * 100.0)
            }
            FlowNodeType::Vote => format!("陽性票占比 ≥ {:.2}", self.threshold.unwrap_or(0.5)),
            FlowNodeType::Threshold => format!("機率 ≥ {:.3}", self.threshold.unwrap_or(0.5)),
            FlowNodeType::Switch | FlowNodeType::Condition => {
                let op = self.op.unwrap_or(SwitchOp::Lab).as_str();
                if op == "lab" {
                    "任一 LAB_* 有值".into()
                } else {
                    format!(
                        "{} {} {}",
                        self.field.as_deref().unwrap_or("欄位"),
                        op,
                        self.value.as_deref().unwrap_or("")
                    )
                }
            }
            FlowNodeType::Rescue => "主判陰性時啟動第二路".into(),
            FlowNodeType::Output => "輸出最終分數與分類".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowTemplate {
    SingleModel,
    DualBlend,
    DualVote,
    ConditionalSwitch,
    NegativeRescue,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FlowValidationError {
    pub node_id: Option<String>,
    pub message: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowValidationReport {
    pub valid: bool,
    pub node_count: usize,
    pub model_count: usize,
    pub errors: Vec<FlowValidationError>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowDraft {
    pub name: String,
    pub source_id: Option<String>,
    pub nodes: Vec<FlowNode>,
    #[serde(skip)]
    undo_stack: Vec<Vec<FlowNode>>,
    #[serde(skip)]
    redo_stack: Vec<Vec<FlowNode>>,
    #[serde(skip)]
    clipboard: Vec<FlowNode>,
    #[serde(skip)]
    pub snap_to_grid: bool,
}

impl Default for FlowDraft {
    fn default() -> Self {
        Self::from_template(FlowTemplate::DualBlend)
    }
}

impl FlowDraft {
    pub fn from_template(template: FlowTemplate) -> Self {
        let nodes = match template {
            FlowTemplate::SingleModel => vec![
                node("n1", FlowNodeType::Input, 220.0, 28.0, vec![]),
                node("n2", FlowNodeType::Model, 220.0, 146.0, vec!["n1"]),
                node("n3", FlowNodeType::Output, 220.0, 264.0, vec!["n2"]),
            ],
            FlowTemplate::DualBlend => {
                let mut blend = node("n4", FlowNodeType::Blend, 220.0, 264.0, vec!["n2", "n3"]);
                blend.weight = Some(0.65);
                let mut th = node("n5", FlowNodeType::Threshold, 220.0, 382.0, vec!["n4"]);
                th.threshold = Some(0.5);
                vec![
                    node("n1", FlowNodeType::Input, 220.0, 28.0, vec![]),
                    node("n2", FlowNodeType::Model, 76.0, 146.0, vec!["n1"]),
                    node("n3", FlowNodeType::Model, 364.0, 146.0, vec!["n1"]),
                    blend,
                    th,
                    node("n6", FlowNodeType::Output, 220.0, 500.0, vec!["n5"]),
                ]
            }
            FlowTemplate::DualVote => {
                let mut vote = node("n4", FlowNodeType::Vote, 220.0, 264.0, vec!["n2", "n3"]);
                vote.threshold = Some(0.5);
                vec![
                    node("n1", FlowNodeType::Input, 220.0, 28.0, vec![]),
                    node("n2", FlowNodeType::Model, 76.0, 146.0, vec!["n1"]),
                    node("n3", FlowNodeType::Model, 364.0, 146.0, vec!["n1"]),
                    vote,
                    node("n5", FlowNodeType::Output, 220.0, 382.0, vec!["n4"]),
                ]
            }
            FlowTemplate::ConditionalSwitch => {
                let mut sw = node("n4", FlowNodeType::Switch, 220.0, 264.0, vec!["n2", "n3"]);
                sw.op = Some(SwitchOp::Lab);
                vec![
                    node("n1", FlowNodeType::Input, 220.0, 28.0, vec![]),
                    node("n2", FlowNodeType::Model, 76.0, 146.0, vec!["n1"]),
                    node("n3", FlowNodeType::Model, 364.0, 146.0, vec!["n1"]),
                    sw,
                    node("n5", FlowNodeType::Output, 220.0, 382.0, vec!["n4"]),
                ]
            }
            FlowTemplate::NegativeRescue => vec![
                node("n1", FlowNodeType::Input, 220.0, 28.0, vec![]),
                node("n2", FlowNodeType::Model, 76.0, 146.0, vec!["n1"]),
                node("n3", FlowNodeType::Model, 364.0, 146.0, vec!["n1"]),
                node("n4", FlowNodeType::Rescue, 220.0, 264.0, vec!["n2", "n3"]),
                node("n5", FlowNodeType::Output, 220.0, 382.0, vec!["n4"]),
            ],
        };
        Self {
            name: "自訂流程草稿".into(),
            source_id: None,
            nodes,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            clipboard: Vec::new(),
            snap_to_grid: true,
        }
    }

    pub fn snapshot_undo(&mut self) {
        self.undo_stack.push(self.nodes.clone());
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.nodes.clone());
            self.nodes = prev;
            return true;
        }
        false
    }

    pub fn redo(&mut self) -> bool {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.nodes.clone());
            self.nodes = next;
            return true;
        }
        false
    }

    pub fn next_node_id(&self) -> String {
        let max_num = self
            .nodes
            .iter()
            .filter_map(|n| n.id.strip_prefix('n')?.parse::<u32>().ok())
            .max()
            .unwrap_or(0);
        format!("n{}", max_num + 1)
    }

    pub fn add_node(&mut self, kind: FlowNodeType, x: f32, y: f32) -> String {
        self.snapshot_undo();
        let id = self.next_node_id();
        let (sx, sy) = self.maybe_snap(x, y);
        let mut n = node(&id, kind, sx, sy, vec![]);
        if matches!(kind, FlowNodeType::Blend | FlowNodeType::Ensemble) {
            n.weight = Some(0.5);
        } else if matches!(kind, FlowNodeType::Threshold | FlowNodeType::Vote) {
            n.threshold = Some(0.5);
        } else if matches!(kind, FlowNodeType::Switch | FlowNodeType::Condition) {
            n.op = Some(SwitchOp::Lab);
        }
        self.nodes.push(n);
        id
    }

    pub fn delete_nodes(&mut self, ids: &HashSet<String>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        self.snapshot_undo();
        let before = self.nodes.len();
        self.nodes.retain(|n| {
            !ids.contains(&n.id) || matches!(n.kind, FlowNodeType::Input | FlowNodeType::Output)
        });
        let kept: HashSet<String> = self.nodes.iter().map(|n| n.id.clone()).collect();
        for n in &mut self.nodes {
            n.inputs.retain(|src| kept.contains(src));
        }
        before - self.nodes.len()
    }

    pub fn connect(&mut self, from_id: &str, to_id: &str) -> Result<(), String> {
        if from_id == to_id {
            return Err("不可將節點連接到自身".into());
        }
        if !self.nodes.iter().any(|n| n.id == from_id) {
            return Err(format!("找不到來源節點 {from_id}"));
        }
        let Some(pos) = self.nodes.iter().position(|n| n.id == to_id) else {
            return Err(format!("找不到目標節點 {to_id}"));
        };
        let arity = self.nodes[pos].kind.expected_arity();
        if arity == 0 {
            return Err("輸入資料節點不可接收上游連線".into());
        }
        if self.nodes[pos].inputs.iter().any(|s| s == from_id) {
            return Err("此連線已存在".into());
        }
        self.snapshot_undo();
        let target = &mut self.nodes[pos];
        if target.inputs.len() >= arity {
            target.inputs.remove(0);
        }
        target.inputs.push(from_id.to_owned());
        Ok(())
    }

    pub fn disconnect(&mut self, from_id: &str, to_id: &str) -> bool {
        let Some(pos) = self.nodes.iter().position(|n| n.id == to_id) else {
            return false;
        };
        if !self.nodes[pos].inputs.iter().any(|s| s == from_id) {
            return false;
        }
        self.snapshot_undo();
        self.nodes[pos].inputs.retain(|s| s != from_id);
        true
    }

    pub fn copy_selected(&mut self, ids: &HashSet<String>) {
        self.clipboard = self
            .nodes
            .iter()
            .filter(|n| {
                ids.contains(&n.id) && !matches!(n.kind, FlowNodeType::Input | FlowNodeType::Output)
            })
            .cloned()
            .collect();
    }

    pub fn paste(&mut self) -> Vec<String> {
        if self.clipboard.is_empty() {
            return Vec::new();
        }
        self.snapshot_undo();
        let mut new_ids = Vec::new();
        let mut id_map = HashMap::new();
        let copies = self.clipboard.clone();
        for c in &copies {
            let nid = self.next_node_id();
            id_map.insert(c.id.clone(), nid.clone());
            let (nx, ny) = self.maybe_snap(c.x + 36.0, c.y + 36.0);
            let mut cloned = c.clone();
            cloned.id = nid.clone();
            cloned.x = nx;
            cloned.y = ny;
            cloned.inputs.clear();
            self.nodes.push(cloned);
            new_ids.push(nid);
        }
        // Preserve internal edges among pasted nodes
        for c in &copies {
            if let Some(new_to) = id_map.get(&c.id)
                && let Some(target) = self.nodes.iter_mut().find(|n| &n.id == new_to)
            {
                for src in &c.inputs {
                    if let Some(new_src) = id_map.get(src) {
                        target.inputs.push(new_src.clone());
                    }
                }
            }
        }
        new_ids
    }

    pub fn maybe_snap(&self, x: f32, y: f32) -> (f32, f32) {
        if self.snap_to_grid {
            (
                ((x / GRID_STEP).round() * GRID_STEP).max(16.0),
                ((y / GRID_STEP).round() * GRID_STEP).max(16.0),
            )
        } else {
            (x.max(16.0), y.max(16.0))
        }
    }

    /// Topological layered auto-layout preserving DAG flow direction top-to-bottom.
    pub fn auto_layout(&mut self) {
        self.snapshot_undo();
        let mut depth: HashMap<String, usize> = HashMap::new();
        let by_id: HashMap<String, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.clone(), i))
            .collect();

        for _ in 0..self.nodes.len() {
            for n in &self.nodes {
                let d = if n.kind == FlowNodeType::Input {
                    0
                } else {
                    n.inputs
                        .iter()
                        .filter_map(|src| depth.get(src).copied())
                        .max()
                        .map(|m| m + 1)
                        .unwrap_or(1)
                };
                depth.insert(n.id.clone(), d);
            }
        }

        let max_d = depth.values().copied().max().unwrap_or(1);
        for n in &self.nodes {
            if n.kind == FlowNodeType::Output {
                depth.insert(n.id.clone(), max_d.max(2));
            }
        }

        let mut layers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let d = *depth.get(&n.id).unwrap_or(&1);
            layers.entry(d).or_default().push(i);
        }

        let _ = by_id;
        let max_cols = layers.values().map(Vec::len).max().unwrap_or(1);
        let dx = 236.0f32;
        let dy = 118.0f32;
        let total_w = 80.0 + (max_cols.saturating_sub(1) as f32) * dx + NODE_WIDTH;

        for (layer_idx, node_indices) in layers {
            let count = node_indices.len();
            let row_w = (count.saturating_sub(1) as f32) * dx + NODE_WIDTH;
            let start_x = ((total_w - row_w) * 0.5).max(36.0);
            let y = 28.0 + (layer_idx as f32) * dy;
            for (c, idx) in node_indices.into_iter().enumerate() {
                self.nodes[idx].x = start_x + (c as f32) * dx;
                self.nodes[idx].y = y;
            }
        }
    }

    pub fn align_selected_left(&mut self, ids: &HashSet<String>) {
        if ids.len() < 2 {
            return;
        }
        let min_x = self
            .nodes
            .iter()
            .filter(|n| ids.contains(&n.id))
            .map(|n| n.x)
            .fold(f32::INFINITY, f32::min);
        if !min_x.is_finite() {
            return;
        }
        self.snapshot_undo();
        for n in &mut self.nodes {
            if ids.contains(&n.id) {
                n.x = min_x;
            }
        }
    }

    /// Strict client-side DAG, cycle, arity, weight, and semantic type validation
    /// mirroring `esur_desktop/model_runtime/flow.py:check_graph`.
    /// Backend `compose_flow` remains the authoritative final validator on save!
    pub fn validate(&self) -> FlowValidationReport {
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let by_id: HashMap<&str, &FlowNode> =
            self.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

        let inputs: Vec<&FlowNode> = self
            .nodes
            .iter()
            .filter(|n| n.kind == FlowNodeType::Input)
            .collect();
        let outputs: Vec<&FlowNode> = self
            .nodes
            .iter()
            .filter(|n| n.kind == FlowNodeType::Output)
            .collect();
        let models: Vec<&FlowNode> = self
            .nodes
            .iter()
            .filter(|n| n.kind == FlowNodeType::Model)
            .collect();

        if inputs.len() != 1 {
            errors.push(FlowValidationError {
                node_id: None,
                message: format!(
                    "流程必須剛好有 1 個「輸入資料」節點（目前 {} 個）。",
                    inputs.len()
                ),
            });
        }
        if outputs.len() != 1 {
            errors.push(FlowValidationError {
                node_id: None,
                message: format!(
                    "流程必須剛好有 1 個「最終輸出」節點（目前 {} 個）。",
                    outputs.len()
                ),
            });
        }
        if models.is_empty() || models.len() > 8 {
            errors.push(FlowValidationError {
                node_id: None,
                message: format!("模型節點數須介於 1 至 8 個（目前 {} 個）。", models.len()),
            });
        }
        if self.nodes.len() > 40 {
            warnings.push(format!(
                "目前畫布共有 {} 個節點（正式儲存上限為 40 節點；此畫布適合作壓力渲染測試）。",
                self.nodes.len()
            ));
        }

        for n in &self.nodes {
            let need = n.kind.expected_arity();
            if n.inputs.len() != need {
                errors.push(FlowValidationError {
                    node_id: Some(n.id.clone()),
                    message: format!(
                        "節點 {}（{}）需要 {} 條輸入連線，目前為 {} 條。",
                        n.id,
                        n.kind.label_zh(),
                        need,
                        n.inputs.len()
                    ),
                });
            }
            let uniq: HashSet<&str> = n.inputs.iter().map(String::as_str).collect();
            if uniq.len() != n.inputs.len() {
                errors.push(FlowValidationError {
                    node_id: Some(n.id.clone()),
                    message: format!("節點 {} 存在重複的來源連線。", n.id),
                });
            }
            for src in &n.inputs {
                if !by_id.contains_key(src.as_str()) {
                    errors.push(FlowValidationError {
                        node_id: Some(n.id.clone()),
                        message: format!("節點 {} 指向不存在的上游節點 {}。", n.id, src),
                    });
                }
            }
            if matches!(n.kind, FlowNodeType::Blend | FlowNodeType::Ensemble) {
                let w = n.weight.unwrap_or(-1.0);
                if !(0.0..=1.0).contains(&w) || !w.is_finite() {
                    errors.push(FlowValidationError {
                        node_id: Some(n.id.clone()),
                        message: format!("節點 {} 的融合權重必須介於 0.0 至 1.0。", n.id),
                    });
                }
            }
            if matches!(n.kind, FlowNodeType::Threshold | FlowNodeType::Vote) {
                let th = n.threshold.unwrap_or(-1.0);
                if !(0.0..=1.0).contains(&th) || !th.is_finite() {
                    errors.push(FlowValidationError {
                        node_id: Some(n.id.clone()),
                        message: format!("節點 {} 的門檻必須介於 0.0 至 1.0。", n.id),
                    });
                }
            }
        }

        // Cycle detection & reachability from Output via reverse DFS
        let mut color: HashMap<&str, u8> = HashMap::new(); // 0=unvisited, 1=visiting, 2=done
        let mut has_cycle = false;
        fn dfs<'a>(
            id: &'a str,
            by_id: &HashMap<&'a str, &'a FlowNode>,
            color: &mut HashMap<&'a str, u8>,
            has_cycle: &mut bool,
        ) {
            color.insert(id, 1);
            if let Some(n) = by_id.get(id) {
                for src in &n.inputs {
                    match color.get(src.as_str()).copied().unwrap_or(0) {
                        1 => *has_cycle = true,
                        0 => dfs(src.as_str(), by_id, color, has_cycle),
                        _ => {}
                    }
                }
            }
            color.insert(id, 2);
        }

        if let Some(out) = outputs.first() {
            dfs(out.id.as_str(), &by_id, &mut color, &mut has_cycle);
            if has_cycle {
                errors.push(FlowValidationError {
                    node_id: None,
                    message: "流程圖包含循環相依（非合法 DAG），請移除迴圈連線。".into(),
                });
            }
            for n in &self.nodes {
                if !color.contains_key(n.id.as_str()) {
                    errors.push(FlowValidationError {
                        node_id: Some(n.id.clone()),
                        message: format!(
                            "節點 {}（{}）未連接到最終輸出。",
                            n.id,
                            n.kind.label_zh()
                        ),
                    });
                }
            }
        }

        // Semantic output/input type verification (data / score / decision / both)
        if !has_cycle && errors.is_empty() {
            let mut out_type: HashMap<&str, &'static str> = HashMap::new();
            for _ in 0..self.nodes.len() {
                for n in &self.nodes {
                    if out_type.contains_key(n.id.as_str()) {
                        continue;
                    }
                    if !n.inputs.iter().all(|s| out_type.contains_key(s.as_str())) {
                        continue;
                    }
                    let produced = match n.kind {
                        FlowNodeType::Input
                        | FlowNodeType::Preprocessing
                        | FlowNodeType::FeatureSelection => "data",
                        FlowNodeType::Model => "both",
                        FlowNodeType::Blend | FlowNodeType::Ensemble => {
                            for src in &n.inputs {
                                if !matches!(out_type[src.as_str()], "both" | "score") {
                                    errors.push(FlowValidationError {
                                        node_id: Some(n.id.clone()),
                                        message: format!(
                                            "加權融合節點 {} 僅能接收機率分數來源（{} 不相容）。",
                                            n.id, src
                                        ),
                                    });
                                }
                            }
                            "score"
                        }
                        FlowNodeType::Threshold => {
                            for src in &n.inputs {
                                if !matches!(out_type[src.as_str()], "both" | "score") {
                                    errors.push(FlowValidationError {
                                        node_id: Some(n.id.clone()),
                                        message: format!(
                                            "分類門檻節點 {} 需要機率分數輸入（{} 不相容）。",
                                            n.id, src
                                        ),
                                    });
                                }
                            }
                            "decision"
                        }
                        FlowNodeType::Vote
                        | FlowNodeType::Switch
                        | FlowNodeType::Condition
                        | FlowNodeType::Rescue
                        | FlowNodeType::Output => {
                            for src in &n.inputs {
                                if !matches!(out_type[src.as_str()], "both" | "decision") {
                                    errors.push(FlowValidationError {
                                        node_id: Some(n.id.clone()),
                                        message: format!("節點 {} 需要分類判定輸入，不可直接接未經門檻的融合分數 {}。", n.id, src),
                                    });
                                }
                            }
                            "decision"
                        }
                    };
                    out_type.insert(n.id.as_str(), produced);
                }
            }
        }

        FlowValidationReport {
            valid: errors.is_empty(),
            node_count: self.nodes.len(),
            model_count: models.len(),
            errors,
            warnings,
        }
    }

    /// Exports JSON matching `desktop-electron/backend.py:compose_flow`.
    pub fn to_backend_graph_json(&self) -> serde_json::Value {
        let nodes: Vec<serde_json::Value> = self
            .nodes
            .iter()
            .map(|n| {
                let mut obj = serde_json::json!({
                    "id": n.id,
                    "type": n.kind.backend_type(),
                    "x": n.x.round() as i32,
                    "y": n.y.round() as i32,
                    "inputs": n.inputs,
                });
                let map = obj.as_object_mut().unwrap();
                if let Some(m) = &n.model_id {
                    map.insert("modelId".into(), serde_json::json!(m));
                }
                if let Some(nm) = &n.name {
                    map.insert("name".into(), serde_json::json!(nm));
                }
                if let Some(w) = n.weight {
                    map.insert("weight".into(), serde_json::json!(w));
                }
                if let Some(t) = n.threshold {
                    map.insert("threshold".into(), serde_json::json!(t));
                }
                if let Some(op) = n.op {
                    map.insert("op".into(), serde_json::json!(op.as_str()));
                }
                if let Some(f) = &n.field {
                    map.insert("field".into(), serde_json::json!(f));
                }
                if let Some(v) = &n.value {
                    map.insert("value".into(), serde_json::json!(v));
                }
                obj
            })
            .collect();
        let mut root = serde_json::json!({
            "name": self.name,
            "nodes": nodes,
        });
        if let Some(sid) = &self.source_id {
            root.as_object_mut()
                .unwrap()
                .insert("sourceId".into(), serde_json::json!(sid));
        }
        root
    }
}

fn node(id: &str, kind: FlowNodeType, x: f32, y: f32, inputs: Vec<&str>) -> FlowNode {
    FlowNode {
        id: id.into(),
        kind,
        x,
        y,
        inputs: inputs.into_iter().map(ToOwned::to_owned).collect(),
        model_id: None,
        name: None,
        weight: None,
        threshold: None,
        op: None,
        field: None,
        value: None,
        highlighted: false,
        stage_note: None,
    }
}

/// Generates a deterministic multi-layer DAG of 100, 500, 1,000, or 2,000 nodes for GPU canvas
/// performance stress benchmarking (exact Seed 20261213).
pub fn generate_stress_dag(node_count: usize) -> FlowDraft {
    let target = node_count.clamp(10, 2000);
    let cols_per_layer: usize = match target {
        0..=150 => 10,
        151..=600 => 20,
        601..=1200 => 25,
        _ => 40,
    };
    let dx = 236.0f32;
    let dy = 114.0f32;
    let pad_x = 40.0f32;
    let pad_y = 32.0f32;

    let inner_count = target.saturating_sub(2);
    let inner_layers = inner_count.div_ceil(cols_per_layer);
    let total_w = pad_x * 2.0 + (cols_per_layer as f32 - 1.0) * dx + NODE_WIDTH;
    let center_x = (total_w - NODE_WIDTH) * 0.5;

    let mut nodes = Vec::with_capacity(target);
    let mut layer_ranges: Vec<(usize, usize)> = Vec::new();

    let mut n1 = node("n1", FlowNodeType::Input, center_x, pad_y, vec![]);
    n1.highlighted = true;
    nodes.push(n1);
    layer_ranges.push((0, 1));

    let kinds = [
        FlowNodeType::Model,
        FlowNodeType::Switch,
        FlowNodeType::Blend,
        FlowNodeType::Vote,
        FlowNodeType::Threshold,
        FlowNodeType::Rescue,
    ];
    let mut placed = 0usize;
    for l in 0..inner_layers {
        let count_in_layer = (inner_count - placed).min(cols_per_layer);
        let start_idx = nodes.len();
        let row_w = (count_in_layer as f32 - 1.0) * dx + NODE_WIDTH;
        let row_start_x = (total_w - row_w) * 0.5;
        let y = pad_y + ((l + 1) as f32) * dy;
        let (prev_s, prev_e) = layer_ranges[l];
        let prev_len = prev_e - prev_s;

        for c in 0..count_in_layer {
            let seq = nodes.len() + 1;
            let kind = if l == 0 {
                FlowNodeType::Model
            } else {
                kinds[(l + c) % kinds.len()]
            };
            let mut in_ids = Vec::new();
            let p1 = prev_s + ((c * prev_len) / count_in_layer.max(1)).min(prev_len - 1);
            in_ids.push(nodes[p1].id.clone());
            if kind.expected_arity() == 2 && prev_len > 1 {
                let p2 = prev_s + ((p1 - prev_s + 1) % prev_len);
                in_ids.push(nodes[p2].id.clone());
            }
            let mut nd = FlowNode {
                id: format!("n{seq}"),
                kind,
                x: row_start_x + (c as f32) * dx,
                y,
                inputs: in_ids,
                model_id: None,
                name: Some(format!("模擬節點 M{seq:04}")),
                weight: Some(0.55),
                threshold: Some(0.50),
                op: Some(SwitchOp::Lab),
                field: None,
                value: None,
                highlighted: c == count_in_layer / 2,
                stage_note: None,
            };
            if kind == FlowNodeType::Model {
                nd.stage_note = Some(format!("模擬子模型 M{seq:04}"));
            }
            nodes.push(nd);
            placed += 1;
        }
        layer_ranges.push((start_idx, nodes.len()));
    }

    let (last_s, last_e) = *layer_ranges.last().unwrap();
    let out_y = pad_y + ((inner_layers + 1) as f32) * dy;
    let out_inputs: Vec<String> = (last_s..last_e.min(last_s + 4))
        .map(|i| nodes[i].id.clone())
        .collect();
    let mut out_node = FlowNode {
        id: format!("n{}", nodes.len() + 1),
        kind: FlowNodeType::Output,
        x: center_x,
        y: out_y,
        inputs: out_inputs,
        model_id: None,
        name: None,
        weight: None,
        threshold: None,
        op: None,
        field: None,
        value: None,
        highlighted: true,
        stage_note: Some(format!("模擬壓力測試終點（共 {target} 節點）")),
    };
    out_node.highlighted = true;
    nodes.push(out_node);

    FlowDraft {
        name: format!("壓力測試畫布（{target} 節點）"),
        source_id: None,
        nodes,
        undo_stack: Vec::new(),
        redo_stack: Vec::new(),
        clipboard: Vec::new(),
        snap_to_grid: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_templates_pass_dag_and_type_validation() {
        for tmpl in [
            FlowTemplate::SingleModel,
            FlowTemplate::DualBlend,
            FlowTemplate::DualVote,
            FlowTemplate::ConditionalSwitch,
            FlowTemplate::NegativeRescue,
        ] {
            let d = FlowDraft::from_template(tmpl);
            let rep = d.validate();
            assert!(rep.valid, "template {:?} errors: {:?}", tmpl, rep.errors);
        }
    }

    #[test]
    fn rejects_cycle_invalid_blend_weight_and_disconnected_nodes() {
        let mut d = FlowDraft::from_template(FlowTemplate::DualBlend);
        // Introduce cycle n2 -> n4 -> n2
        d.nodes[1].inputs.push("n4".into());
        assert!(!d.validate().valid);

        // Invalid blend weight > 1.0
        let mut d2 = FlowDraft::from_template(FlowTemplate::DualBlend);
        d2.nodes[3].weight = Some(1.5);
        assert!(!d2.validate().valid);

        // Disconnected orphan node
        let mut d3 = FlowDraft::from_template(FlowTemplate::SingleModel);
        let orphan = d3.add_node(FlowNodeType::Threshold, 500.0, 200.0);
        let rep = d3.validate();
        assert!(!rep.valid);
        assert!(
            rep.errors
                .iter()
                .any(|e| e.node_id.as_deref() == Some(&orphan))
        );
    }

    #[test]
    fn undo_redo_copy_paste_and_stress_dags_100_to_2000() {
        let mut d = FlowDraft::from_template(FlowTemplate::SingleModel);
        let added = d.add_node(FlowNodeType::Threshold, 400.0, 200.0);
        assert_eq!(d.nodes.len(), 4);
        let set: HashSet<String> = [added.clone()].into_iter().collect();
        d.copy_selected(&set);
        let pasted = d.paste();
        assert_eq!(pasted.len(), 1);
        assert_eq!(d.nodes.len(), 5);
        assert!(d.undo());
        assert_eq!(d.nodes.len(), 4);
        assert!(d.redo());
        assert_eq!(d.nodes.len(), 5);

        for count in [100usize, 500, 1000, 2000] {
            let g = generate_stress_dag(count);
            assert_eq!(g.nodes.len(), count);
        }
    }
}
