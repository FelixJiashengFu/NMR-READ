use egui_snarl::Snarl;
pub use nmr_workflow::{
    IntensityScale, NmrNode, NodeCategory, NodeDescriptor, NodeOutput, PALETTE_NODES, PinKind,
    PinSpec, WorkflowPreset,
};

/// UI pin color mapping kept inside `nmr-read-gui` so `nmr-workflow` stays headless.
pub fn pin_color(kind: PinKind) -> egui::Color32 {
    match kind {
        PinKind::Signal1D => egui::Color32::from_rgb(0x4f, 0xc3, 0xf7), // Cyan-blue
        PinKind::Signal2D => egui::Color32::from_rgb(0xab, 0x47, 0xbc), // Purple
        PinKind::PeakList => egui::Color32::from_rgb(0xff, 0xb7, 0x4d), // Amber
    }
}

/// Build ready-to-run workflow presets as an `egui_snarl::Snarl<NmrNode>`.
pub fn build_preset_snarl(preset: WorkflowPreset) -> Snarl<NmrNode> {
    let graph = nmr_workflow::build_preset_graph(preset);
    crate::engine::workflow_graph_to_snarl(&graph).expect("built-in preset must convert to Snarl")
}
