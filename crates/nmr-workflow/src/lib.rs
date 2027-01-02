//! Headless processing graph model, `.nmrflow.json` document schema,
//! analysis settings, presets, and topological evaluation engine shared by
//! NMR-READ Studio (`nmr-read-gui`) and the CLI (`nmr-read-cli`).

pub mod analysis;
pub mod engine;
pub mod graph;
pub mod nodes;
pub mod presets;

pub use analysis::{
    AnalysisPage, AnalysisSettings, ExplorerSettings, IntegralSettings, OverlayLayer,
    evaluate_saved_explorers, evaluate_saved_integrals, evaluate_saved_qnmr,
};
pub use engine::{
    EvalResults, NodeDiagnostic, evaluate_document, evaluate_graph, evaluate_graph_incremental,
    evaluate_graph_incremental_with_clock, evaluate_graph_with_clock, register_loaded_dataset,
};
pub use graph::{
    InPinId, LoadedSource, NodeId, NodePos, OutPinId, Wire, WorkflowDocument, WorkflowGraph,
    WorkflowNode,
};
pub use nodes::{
    BASELINE_LAMBDA_EXP_MAX, BASELINE_LAMBDA_EXP_MIN, DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER,
    DEFAULT_AUTO_REF_WINDOW_PPM, DEFAULT_BASELINE_LAMBDA_EXP, DEFAULT_BASELINE_POLY_DEGREE,
    DEFAULT_DC_TAIL_FRACTION, DEFAULT_PEAK_GAP, DEFAULT_PEAK_SNR, DEFAULT_SG_HALF_WINDOW,
    DEFAULT_SG_POLY_ORDER, IntensityScale, NmrNode, NodeCategory, NodeDescriptor, NodeOutput,
    PALETTE_NODES, PinKind, PinSpec, Plot2DMode, SyntheticPseudo2DKind, WorkflowPreset,
};
pub use presets::build_preset_graph;
