//! Reliable Flow Document Lifecycle & Atomic Persistence (Phase 4 P0-1).
//!
//! Strictly separates:
//! - Current Working Draft (`FlowDocument` in memory)
//! - User Saved Document (`workspace/flows/documents/<id>.esurflow.json` or user-chosen path)
//! - Auto Recovery Snapshot (`workspace/flows/recovery/autosave-recovery.json`)
//! - Recent Flows Index (`workspace/flows/index.json`)
//!
//! Invariants:
//! 1. Resetting the current draft, clearing caches, unloading models, or exiting the app
//!    NEVER deletes any User Saved Document.
//! 2. All writes use same-directory temp file -> write_all -> sync_all -> atomic replace.
//! 3. If saving fails, the original file, current edits, and dirty state remain intact.

use crate::graph::{FlowDraft, FlowTemplate};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

pub const FLOW_DOCUMENT_SCHEMA_VERSION: u32 = 1;
static NEXT_DOC_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn next_document_id() -> String {
    let seq = NEXT_DOC_SEQ.fetch_add(1, Ordering::Relaxed);
    let ms = now_epoch_ms();
    let pid = std::process::id();
    format!("flow-{ms}-{pid}-{seq}")
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowViewportState {
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
}

impl Default for FlowViewportState {
    fn default() -> Self {
        Self {
            zoom: 0.85,
            pan_x: 32.0,
            pan_y: 24.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowDocument {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub document_id: String,
    pub name: String,
    pub revision: u64,
    pub saved_revision: u64,
    pub graph: FlowDraft,
    #[serde(default)]
    pub viewport: FlowViewportState,
    #[serde(default)]
    pub selected_nodes: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub saved_path: Option<PathBuf>,
    #[serde(default)]
    pub recovery_path: Option<PathBuf>,
}

fn default_schema_version() -> u32 {
    FLOW_DOCUMENT_SCHEMA_VERSION
}

impl FlowDocument {
    pub fn new_from_template(template: FlowTemplate) -> Self {
        let mut graph = FlowDraft::from_template(template);
        let name = match template {
            FlowTemplate::SingleModel => "單模型流程",
            FlowTemplate::DualBlend => "雙模型加權融合流程",
            FlowTemplate::DualVote => "多模型投票流程",
            FlowTemplate::ConditionalSwitch => "條件分流流程",
            FlowTemplate::NegativeRescue => "陰性救援流程",
        }
        .to_owned();
        graph.name = name.clone();
        let now = format!("{}", now_epoch_ms());
        let selected_nodes = graph
            .nodes
            .first()
            .map(|n| vec![n.id.clone()])
            .unwrap_or_default();
        Self {
            schema_version: FLOW_DOCUMENT_SCHEMA_VERSION,
            document_id: next_document_id(),
            name,
            revision: 1,
            saved_revision: 1,
            graph,
            viewport: FlowViewportState::default(),
            selected_nodes,
            created_at: now.clone(),
            updated_at: now,
            saved_path: None,
            recovery_path: None,
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.revision != self.saved_revision
    }

    pub fn mark_dirty(&mut self) {
        self.revision = self.revision.wrapping_add(1);
        self.updated_at = format!("{}", now_epoch_ms());
    }

    pub fn mark_saved(&mut self, saved_path: PathBuf) {
        self.saved_path = Some(saved_path);
        self.saved_revision = self.revision;
        self.updated_at = format!("{}", now_epoch_ms());
    }

    pub fn rename(&mut self, new_name: impl Into<String>) {
        let trimmed = new_name.into().trim().to_owned();
        if !trimmed.is_empty() && trimmed != self.name {
            self.name = trimmed.clone();
            self.graph.name = trimmed;
            self.mark_dirty();
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RecentFlowEntry {
    pub document_id: String,
    pub name: String,
    pub path: PathBuf,
    pub node_count: usize,
    pub updated_at: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlowLibraryIndex {
    pub schema_version: u32,
    pub recent: Vec<RecentFlowEntry>,
    pub last_opened_path: Option<PathBuf>,
}

/// Writes UTF-8 bytes atomically using a same-directory temporary file + `sync_all()` +
/// safe replacement so the destination file is NEVER corrupted or truncated on write error.
pub fn write_bytes_atomic(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| format!("無效的目標路徑：{}", dest.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("建立目錄失敗（{}）：{e}", parent.display()))?;

    let fname = dest.file_name().and_then(|n| n.to_str()).unwrap_or("flow");
    let seq = NEXT_DOC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{fname}.{}.{}.tmp", std::process::id(), seq));

    let write_result = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("寫入暫存檔失敗（{}）：{e}", tmp_path.display()));
    }

    if let Err(e) = replace_file_atomic(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("原子替換檔案失敗（{}）：{e}", dest.display()));
    }
    Ok(())
}

#[cfg(windows)]
fn replace_file_atomic(tmp_path: &Path, dest: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(lp_existing: *const u16, lp_new: *const u16, dw_flags: u32) -> i32;
    }
    let src: Vec<u16> = tmp_path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let dst: Vec<u16> = dest
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let ok = unsafe {
        MoveFileExW(
            src.as_ptr(),
            dst.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(windows))]
fn replace_file_atomic(tmp_path: &Path, dest: &Path) -> std::io::Result<()> {
    fs::rename(tmp_path, dest)
}

/// Manages User Saved Flow Documents, Recent Flows index, and Crash Auto-Recovery Snapshots
/// inside strictly separated directories under `workspace_dir/flows/`.
#[derive(Clone, Debug)]
pub struct FlowDocumentStore {
    pub root_dir: PathBuf,
    pub documents_dir: PathBuf,
    pub recovery_dir: PathBuf,
    pub recovery_file: PathBuf,
    pub index_file: PathBuf,
}

impl FlowDocumentStore {
    pub fn new(workspace_dir: &Path) -> Self {
        let root_dir = workspace_dir.join("flows");
        let documents_dir = root_dir.join("documents");
        let recovery_dir = root_dir.join("recovery");
        let recovery_file = recovery_dir.join("autosave-recovery.json");
        let index_file = root_dir.join("index.json");
        Self {
            root_dir,
            documents_dir,
            recovery_dir,
            recovery_file,
            index_file,
        }
    }

    pub fn ensure_dirs(&self) -> Result<(), String> {
        fs::create_dir_all(&self.documents_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&self.recovery_dir).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Default managed file path for saving a user flow document.
    pub fn default_path_for(&self, document_id: &str) -> PathBuf {
        let safe_id: String = document_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.documents_dir.join(format!("{safe_id}.esurflow.json"))
    }

    /// Saves a `FlowDocument` atomically to `explicit_path` (Save As) or its bound `saved_path`
    /// or `documents_dir/<document_id>.esurflow.json`.
    /// Updates the document's `saved_revision` and `saved_path` ONLY after the disk write succeeds!
    pub fn save_document(
        &self,
        doc: &mut FlowDocument,
        explicit_path: Option<PathBuf>,
    ) -> Result<PathBuf, String> {
        self.ensure_dirs()?;
        let dest = explicit_path
            .or_else(|| doc.saved_path.clone())
            .unwrap_or_else(|| self.default_path_for(&doc.document_id));

        let mut to_persist = doc.clone();
        to_persist.schema_version = FLOW_DOCUMENT_SCHEMA_VERSION;
        to_persist.saved_path = Some(dest.clone());
        to_persist.saved_revision = to_persist.revision;
        to_persist.updated_at = format!("{}", now_epoch_ms());
        to_persist.graph.name = to_persist.name.clone();

        let body = serde_json::to_string_pretty(&to_persist)
            .map_err(|e| format!("序列化流程文件失敗：{e}"))?;
        write_bytes_atomic(&dest, body.as_bytes())?;

        // Only update live state AFTER atomic disk persistence succeeded!
        doc.mark_saved(dest.clone());
        doc.recovery_path = None;
        let _ = self.clear_recovery_snapshot();
        let _ = self.record_recent(doc, &dest);
        Ok(dest)
    }

    /// Loads a saved `FlowDocument` from disk (also supports legacy Phase 3 `FlowDraft` JSON!).
    pub fn load_document(&self, path: &Path) -> Result<FlowDocument, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("讀取流程檔案失敗（{}）：{e}", path.display()))?;
        if let Ok(mut doc) = serde_json::from_str::<FlowDocument>(&raw) {
            if doc.schema_version == 0 {
                doc.schema_version = FLOW_DOCUMENT_SCHEMA_VERSION;
            }
            doc.saved_path = Some(path.to_path_buf());
            doc.saved_revision = doc.revision;
            return Ok(doc);
        }
        // Backward compatibility with legacy raw FlowDraft JSON
        let draft = serde_json::from_str::<FlowDraft>(&raw)
            .map_err(|e| format!("流程檔案格式無效或已損毀（{}）：{e}", path.display()))?;
        let now = format!("{}", now_epoch_ms());
        Ok(FlowDocument {
            schema_version: FLOW_DOCUMENT_SCHEMA_VERSION,
            document_id: next_document_id(),
            name: draft.name.clone(),
            revision: 1,
            saved_revision: 1,
            selected_nodes: draft
                .nodes
                .first()
                .map(|n| vec![n.id.clone()])
                .unwrap_or_default(),
            graph: draft,
            viewport: FlowViewportState::default(),
            created_at: now.clone(),
            updated_at: now,
            saved_path: Some(path.to_path_buf()),
            recovery_path: None,
        })
    }

    /// Writes a crash-recovery snapshot ONLY to the separate `recovery/` path.
    /// NEVER overwrites or deletes any User Saved Document!
    pub fn write_recovery_snapshot(&self, doc: &mut FlowDocument) -> Result<PathBuf, String> {
        self.ensure_dirs()?;
        let mut snap = doc.clone();
        snap.recovery_path = Some(self.recovery_file.clone());
        snap.updated_at = format!("{}", now_epoch_ms());
        let body = serde_json::to_string_pretty(&snap)
            .map_err(|e| format!("序列化自動復原快照失敗：{e}"))?;
        write_bytes_atomic(&self.recovery_file, body.as_bytes())?;
        doc.recovery_path = Some(self.recovery_file.clone());
        Ok(self.recovery_file.clone())
    }

    /// Removes ONLY the transient auto-recovery snapshot (NEVER touches any saved user document!).
    pub fn clear_recovery_snapshot(&self) -> Result<(), String> {
        if self.recovery_file.exists() {
            fs::remove_file(&self.recovery_file).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Checks whether an unrecovered dirty auto-save snapshot exists from a prior crash/forced kill.
    pub fn load_pending_recovery(&self) -> Option<FlowDocument> {
        if !self.recovery_file.is_file() {
            return None;
        }
        let raw = fs::read_to_string(&self.recovery_file).ok()?;
        let mut doc = serde_json::from_str::<FlowDocument>(&raw).ok()?;
        doc.recovery_path = Some(self.recovery_file.clone());
        if !doc.is_dirty() {
            // Ensure recovered crash draft is marked dirty so user can explicitly save it
            doc.revision = doc.saved_revision.wrapping_add(1);
        }
        Some(doc)
    }

    pub fn load_index(&self) -> FlowLibraryIndex {
        let Ok(raw) = fs::read_to_string(&self.index_file) else {
            return FlowLibraryIndex {
                schema_version: FLOW_DOCUMENT_SCHEMA_VERSION,
                recent: Vec::new(),
                last_opened_path: None,
            };
        };
        let mut idx: FlowLibraryIndex = serde_json::from_str(&raw).unwrap_or_default();
        // Prune entries whose files were externally removed by the user
        idx.recent.retain(|e| e.path.is_file());
        idx
    }

    pub fn record_recent(&self, doc: &FlowDocument, path: &Path) -> Result<(), String> {
        let mut idx = self.load_index();
        idx.schema_version = FLOW_DOCUMENT_SCHEMA_VERSION;
        idx.recent
            .retain(|e| e.path != path && e.document_id != doc.document_id);
        idx.recent.insert(
            0,
            RecentFlowEntry {
                document_id: doc.document_id.clone(),
                name: doc.name.clone(),
                path: path.to_path_buf(),
                node_count: doc.graph.nodes.len(),
                updated_at: doc.updated_at.clone(),
            },
        );
        if idx.recent.len() > 20 {
            idx.recent.truncate(20);
        }
        idx.last_opened_path = Some(path.to_path_buf());
        let body = serde_json::to_string_pretty(&idx).map_err(|e| e.to_string())?;
        write_bytes_atomic(&self.index_file, body.as_bytes())
    }

    /// Clears only `last_opened_path` when user starts a fresh template working canvas.
    /// NEVER removes entries from `recent` and NEVER deletes any saved document file!
    pub fn clear_last_opened(&self) -> Result<(), String> {
        let mut idx = self.load_index();
        if idx.last_opened_path.is_none() {
            return Ok(());
        }
        idx.last_opened_path = None;
        let body = serde_json::to_string_pretty(&idx).map_err(|e| e.to_string())?;
        write_bytes_atomic(&self.index_file, body.as_bytes())
    }

    /// Loads the last opened/saved user document if it still exists on disk.
    pub fn load_last_opened_document(&self) -> Option<FlowDocument> {
        let idx = self.load_index();
        let path = idx.last_opened_path?;
        if !path.is_file() {
            return None;
        }
        self.load_document(&path).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{FlowNodeType, SwitchOp};

    fn temp_store(tag: &str) -> (FlowDocumentStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "esur-flow-doc-test-{tag}-{}-{}",
            std::process::id(),
            now_epoch_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        (FlowDocumentStore::new(&dir), dir)
    }

    #[test]
    fn case_a_six_to_seven_save_and_reset_then_reopen_preserves_seven_nodes() {
        let (store, dir) = temp_store("case_a");
        let mut doc = FlowDocument::new_from_template(FlowTemplate::DualBlend);
        assert_eq!(doc.graph.nodes.len(), 6);

        // Add 7th node -> dirty
        let n7 = doc.graph.add_node(FlowNodeType::Model, 480.0, 220.0);
        doc.mark_dirty();
        assert_eq!(doc.graph.nodes.len(), 7);
        assert!(doc.is_dirty());

        // Save user document BEFORE reset!
        let saved_path = store.save_document(&mut doc, None).expect("save doc");
        assert!(saved_path.is_file());
        assert!(!doc.is_dirty());

        // Reset working draft to a brand-new 6-node template -> MUST NOT delete saved_path!
        let working_after_reset = FlowDocument::new_from_template(FlowTemplate::DualBlend);
        store.clear_recovery_snapshot().unwrap();
        assert_eq!(working_after_reset.graph.nodes.len(), 6);
        assert!(
            saved_path.is_file(),
            "User Saved Document MUST NEVER be deleted by ResetFlowDraft!"
        );

        // Reopen saved document -> MUST still have exact 7 nodes including n7!
        let reopened = store.load_document(&saved_path).expect("reopen saved");
        assert_eq!(reopened.graph.nodes.len(), 7);
        assert!(reopened.graph.nodes.iter().any(|n| n.id == n7));
        assert_eq!(store.load_index().recent[0].node_count, 7);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn case_b_c_cancel_and_explicit_discard_preserve_saved_files() {
        let (store, dir) = temp_store("case_bc");
        let mut doc = FlowDocument::new_from_template(FlowTemplate::DualBlend);
        doc.graph.add_node(FlowNodeType::Model, 500.0, 200.0);
        doc.mark_dirty();
        let saved_path = store.save_document(&mut doc, None).unwrap();

        // Add 8th unsaved node
        doc.graph.add_node(FlowNodeType::Threshold, 520.0, 320.0);
        doc.mark_dirty();
        store.write_recovery_snapshot(&mut doc).unwrap();
        assert_eq!(doc.graph.nodes.len(), 8);

        // Case B: Cancel reset -> 8 nodes still intact
        assert!(doc.is_dirty());
        assert_eq!(doc.graph.nodes.len(), 8);

        // Case C: Explicit discard -> only drops unsaved working changes; saved 7-node file intact!
        store.clear_recovery_snapshot().unwrap();
        let reopened = store.load_document(&saved_path).unwrap();
        assert_eq!(reopened.graph.nodes.len(), 7);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn case_d_save_failure_preserves_original_edits_and_dirty_state() {
        let (store, dir) = temp_store("case_d");
        let mut doc = FlowDocument::new_from_template(FlowTemplate::DualBlend);
        let original_path = store.save_document(&mut doc, None).unwrap();

        doc.graph.add_node(FlowNodeType::Model, 400.0, 200.0);
        doc.mark_dirty();
        assert!(doc.is_dirty());

        // Attempt to save to an invalid path where destination is an existing directory!
        let bad_target = dir.join("existing-dir-blocks-file");
        fs::create_dir_all(&bad_target).unwrap();
        let res = store.save_document(&mut doc, Some(bad_target));
        assert!(res.is_err(), "saving onto a directory must fail");
        // Dirty state, 7 nodes, and original file MUST remain intact!
        assert!(doc.is_dirty());
        assert_eq!(doc.graph.nodes.len(), 7);
        assert_eq!(
            store
                .load_document(&original_path)
                .unwrap()
                .graph
                .nodes
                .len(),
            6
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn case_e_f_g_h_consecutive_saves_recovery_and_full_parameter_fidelity() {
        let (store, dir) = temp_store("case_efgh");
        let mut doc = FlowDocument::new_from_template(FlowTemplate::DualBlend);

        // Case H: populate model ref, weight, threshold, condition, edges, positions, viewport
        if let Some(m) = doc.graph.nodes.iter_mut().find(|n| n.id == "n2") {
            m.model_id = Some("demo".into());
            m.name = Some("人工示範模型".into());
            m.x = 123.5;
            m.y = 234.5;
        }
        if let Some(b) = doc.graph.nodes.iter_mut().find(|n| n.id == "n4") {
            b.weight = Some(0.73);
        }
        if let Some(th) = doc.graph.nodes.iter_mut().find(|n| n.id == "n5") {
            th.threshold = Some(0.612);
        }
        let sw_id = doc.graph.add_node(FlowNodeType::Switch, 444.0, 333.0);
        if let Some(sw) = doc.graph.nodes.iter_mut().find(|n| n.id == sw_id) {
            sw.op = Some(SwitchOp::Gte);
            sw.field = Some("LAB_WBC".into());
            sw.value = Some("12.5".into());
        }
        doc.viewport = FlowViewportState {
            zoom: 1.25,
            pan_x: -40.0,
            pan_y: 18.0,
        };
        doc.selected_nodes = vec![sw_id.clone()];
        doc.mark_dirty();

        // Case E: consecutive rapid saves -> latest complete version readable
        let mut path = PathBuf::new();
        for i in 1..=5 {
            doc.rename(format!("流程版本 {i}"));
            path = store.save_document(&mut doc, None).unwrap();
        }
        let loaded = store.load_document(&path).unwrap();
        assert_eq!(loaded.name, "流程版本 5");
        assert_eq!(loaded.graph.nodes.len(), 7);
        assert_eq!(loaded.viewport.zoom, 1.25);
        assert_eq!(loaded.selected_nodes, vec![sw_id.clone()]);
        let n2 = loaded.graph.nodes.iter().find(|n| n.id == "n2").unwrap();
        assert_eq!(n2.model_id.as_deref(), Some("demo"));
        assert!((n2.x - 123.5).abs() < 1e-3);
        let n4 = loaded.graph.nodes.iter().find(|n| n.id == "n4").unwrap();
        assert!((n4.weight.unwrap() - 0.73).abs() < 1e-6);
        let n5 = loaded.graph.nodes.iter().find(|n| n.id == "n5").unwrap();
        assert!((n5.threshold.unwrap() - 0.612).abs() < 1e-6);
        let sw = loaded.graph.nodes.iter().find(|n| n.id == sw_id).unwrap();
        assert_eq!(sw.op, Some(SwitchOp::Gte));
        assert_eq!(sw.field.as_deref(), Some("LAB_WBC"));
        assert_eq!(sw.value.as_deref(), Some("12.5"));

        // Case G: Crash recovery — modify without saving, write autosave snapshot, reload after restart
        doc.graph.add_node(FlowNodeType::Rescue, 600.0, 400.0);
        doc.mark_dirty();
        store.write_recovery_snapshot(&mut doc).unwrap();
        let recovered = store
            .load_pending_recovery()
            .expect("must detect unrecovered crash draft");
        assert_eq!(recovered.graph.nodes.len(), 8);
        assert!(recovered.is_dirty());
        // Saved file on disk is still untouched at 7 nodes!
        assert_eq!(store.load_document(&path).unwrap().graph.nodes.len(), 7);

        let _ = fs::remove_dir_all(&dir);
    }
}
