pub mod canvas;
pub mod document;
pub mod graph;
pub mod r4_diagram;

pub use canvas::{CanvasBenchSnapshot, FlowCanvasEvent, FlowCanvasView, PercentilesMs};
pub use document::{
    FLOW_DOCUMENT_SCHEMA_VERSION, FlowDocument, FlowDocumentStore, FlowLibraryIndex,
    FlowViewportState, RecentFlowEntry, write_bytes_atomic,
};
pub use graph::{
    FlowDraft, FlowNode, FlowNodeType, FlowTemplate, FlowValidationError, FlowValidationReport,
    SwitchOp, generate_stress_dag,
};
pub use r4_diagram::{R4StructureSpec, render_r4_structure_diagram};
